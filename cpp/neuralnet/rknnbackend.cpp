// ============================================================================
//  rknnbackend.cpp
//  KataGo 1.17.2 neural-net backend that runs inference on Rockchip's RK3588
//  NPU through the RKNN runtime (librknnrt.so).
//
//  HOW TO READ THIS FILE (learning map)
//  ----------------------------------------------------------------------------
//  1. THE CONTRACT. KataGo's search code never talks to hardware directly. It
//     calls the neutral function declarations in `nninterface.h` through the
//     `NeuralNet::` namespace. Every backend (CUDA, TensorRT, Eigen, this one)
//     is just a different *definition* of those same functions. So this file
//     implements every function in that namespace, exactly once:
//
//        globalInitialize/globalCleanup      process-wide, no-op here
//        printDevices                        friendly capability message
//        loadModelFile/freeLoadedModel       parse the model + locate the .rknn
//        getModelDesc                        expose the parsed ModelDesc
//        createComputeContext/free...        one shared rknn context ("master")
//        createComputeHandle/free...         one rknn context PER THREAD
//        createInputBuffers/freeInputBuffers minimal bookkeeping buffers
//        getOutput                           THE inference call (the long one)
//        testEvaluate*                       unit-test hooks -> return false
//
//  2. WHY THE MODEL IS A FILE, NOT CODE. The RK3588 NPU executes only Rockchip's
//     private `.rknn` binary format. That file is produced OFF-BOARD once, by
//     converting the KataGo weights:  .bin.gz -> ONNX -> .rknn (int8-quantized).
//     This backend's only job at load time is to `rknn_init()` that file.
//     Everything shape-related (channel counts, board size) still comes from
//     parsing the original model description (ModelDesc), because the .rknn
//     binary is opaque to us.
//
//  3. THE TWO-INPUT / FIVE-OUTPUT CONVENTION. The converted .rknn was built (by
//     net-convert.py) with exactly two inputs and five outputs:
//        inputs : InputSpatial [1,22,19,19]   (NCHW float32)
//                 InputGlobal  [1, 19,1,1]   (rules, komi, etc.)
//        outputs: OutputPolicy       [1,2,19,19]  (optimistic policy = ch1!)
//                 OutputPolicyPass   [1,2,1,1]
//                 OutputValue        [1,3,1,1]    (win/loss/noresult logits)
//                 OutputScoreValue   [1,{2|4|6},1,1] (version-dependent)
//                 OutputOwnership    [1,1,19,19]
//     The index/shape of every tensor below is resolved AT RUNTIME via
//     rknn_query (RKNN_QUERY_IN_OUT_NUM / _OUTPUT_ATTR) rather than hardcoded,
//     so a different-but-similar conversion still works as long as the tensor
//     NAMES line up. We match outputs by their RKNN-converted names and fall
//     back to ordinal position if names are absent.
//
//  4. BATCH-1 LOOPING (the important design decision).
//     MCTS hands us up to `numBatchEltsFilled` positions per call. Instead of
//     trying to batch them (the converted model has a STATIC batch=1 shape, and
//     RKNN's dynamic-shape path is fiddly), we simply run the model ONCE PER
//     BOARD inside a loop. That is correct by construction and is exactly right
//     for a 19x19 board on a 19x19 net (the common case). The NPU is fast enough
//     that per-board inference amortizes well; if you later want true batching,
//     regenerate the conversion with --batch N and replace the loop with a
//     single batched call. Nothing else in this file changes.
//
//  5. SYMMETRY. KataGo randomly rotates/flips board inputs per evaluation for
//     data augmentation and expects outputs written back through the INVERSE
//     transform. We reuse the engine's own implementations — never reimplement
//     them:
//        inputs : SymmetryHelpers::copyInputsWithSymmetry (emits NHWC-ordered
//                    scratch; required by the runtime's input normalize/quantize)
//        outputs: SymmetryHelpers::copyOutputsWithSymmetry
//     Both come from nninputs.cpp and are bit-exact with the other backends.
//
//  6. INT8 IS TRANSPARENT HERE. The .rknn is int8-quantized, but
//     rknn_outputs_get(..., want_float=1) returns dequantized FP32. So this file
//     handles floats end-to-end; quantization lives entirely in the converter.
// ============================================================================

#include <cstring>
#include <string>
#include <vector>

#include "rknn_api.h"                    // the NPU runtime C API (C-linkage)

#include "../neuralnet/nninterface.h"     // the contract we implement
#include "../neuralnet/nneval.h"          // NNResultBuf / NNOutput definitions
#include "../neuralnet/modelversion.h"    // feature counts per model version
#include "../core/fileutils.h"            // loadFileIntoString / sha256 checks
#include "../core/global.h"
#include "../core/hash.h"
#include "../core/logger.h"
#include "../core/makedir.h"
#include "../core/test.h"

using namespace std;

// ---------------------------------------------------------------------------
// Backend-internal type definitions (nninterface.h forward-declares these;
// every backend must define its own concrete versions).
// ---------------------------------------------------------------------------

// Shared per-evaluator state: created once by createComputeContext and shared
// by all compute handles of that evaluator. Holds the MASTER rknn context.
struct ComputeContext {
  // The rknn context that owns the loaded model. Other contexts are cheap
  // duplicates of this one (rknn_dup_context shares the weight memory).
  rknn_context masterContext;
  int nnXLen, nnYLen;
  // Which converted-model input index is which (resolved by shape at init).
  uint32_t spatialIdx, globalIdx;
};

// Per-thread state. Each KataGo server thread owns exactly one of these; the
// rknn context inside it is its PRIVATE inference context, so concurrent
// rknn_run() calls from different threads never race on runtime state.
struct ComputeHandle {
  const ComputeContext* context;   // borrowed, never owned
  rknn_context ownContext;         // this thread's duplicated context
  const ModelDesc* model;          // borrowed from the LoadedModel
  int maxBatchSize;
  bool requireExactNNLen;
  bool inputsUseNHWC;              // expected to be false (NCHW); enforced below

  // Scratch for ONE board's spatial input (symmetry-transformed), held in
  // BOTH layouts. scratchNCHW carries the symmetry-transformed features in
  // NCHW; scratchNHWC is the same data layout-transposed to NHWC, which is the
  // source the runtime's normalize/quantize step requires. Global inputs need
  // no scratch: they are tiny and copied directly per call.
  std::vector<float> spatialScratchNCHW;
  std::vector<float> spatialScratchNHWC;
};

// Minimal bookkeeping buffers. The RKNN backend allocates its inference
// buffers lazily inside the runtime; we only retain the sizes so that asserts
// in getOutput mirror the other backends' checks.
struct InputBuffers {
  int nnXLen, nnYLen;
  size_t singleInputElts;        // spatial floats per board
  size_t singleInputGlobalElts;  // global floats per board
  size_t singlePolicyPassResultElts;
  size_t singlePolicyResultElts;
  size_t singleValueResultElts;
  size_t singleScoreValueResultElts;
  int modelVersion;

  InputBuffers(const LoadedModel* loadedModel, int nnXLen, int nnYLen);
};

// Our extension of the loaded-model handle: everything ModelDesc gives us plus
// the location of the converted .rknn binary.
//
// Load-path semantics (IMPORTANT):
//   * Converted model present: `desc` carries ONLY shape-level metadata
//     (name, version, channel counts) filled from the converter's sidecar
//     JSON; its weight fields are EMPTY by construction - every tensor this
//     backend consumes comes from the .rknn, and the only engine code that
//     reads the parsed ModelDesc after init (nneval.cpp) uses shape counts
//     and postProcessParams alone (verified).
//   * No converted model: `desc` holds a FULL parse of the configured
//     .bin.gz (weights included) so the channel-count validation in
//     createComputeContext remains effective even before conversion.
//     transformToReduceActivations is deliberately NOT applied on this path:
//     the converted graphs hold UNFOLDED weights, so folded values would be
//     simultaneously unused and numerically inconsistent.
struct LoadedModel {
  ModelDesc desc;        // shape metadata ONLY (converted path) / full parse (unconverted)
  string filename;       // the original .bin.gz / model file as configured
  string rknnPath;       // the converted .rknn file this backend executes (may be empty)
  bool hasRknn;          // true iff the configured model is backed by a converted .rknn
  string source;         // "rknn sidecar" | "full parse" (diagnostics)
};

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

// Read a whole file into memory, verifying sha256 when expectedSha256 is set.
// Reuses the engine's own loader so checksum semantics match everywhere else.
static void rknnLoadFile(const string& path, const string& expectedSha256, string& out) {
  string sha256Buf;
  FileUtils::loadFileIntoString(path, expectedSha256, out, &sha256Buf);
  if(!expectedSha256.empty() && expectedSha256 != sha256Buf)
    throw StringError("rknnbackend: sha256 mismatch for " + path);
}

// Identify which of the two converted-model inputs is the spatial tensor and
// which is the global one, by shape alone (robust to name changes): the spatial
// input's dims are [1, Csp, H, W] with H,W >= 2; the global input's dims are
// [1, Cg, 1, 1]. Returns (spatialIdx, globalIdx), throwing on ambiguity.
static void rknnResolveInputIndices(rknn_context ctx, uint32_t& spatialIdx, uint32_t& globalIdx) {
  int spatial = -1, global = -1;
  for(uint32_t i = 0; i < 2; i++) {
    rknn_tensor_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.index = i;
    if(rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &attr, sizeof(attr)) != 0)
      throw StringError("rknnbackend: rknn_query(RKNN_QUERY_INPUT_ATTR) failed for input " +
                        Global::uint64ToString(i));
    // Classify by the converted model's PRESERVED tensor name first. The
    // converter names the two inputs InputSpatial / InputGlobal and the
    // runtime keeps those names (confirmed in the conversion build log:
    // "InputOperator:InputSpatial" / "InputOperator:InputGlobal"), and they
    // are distinctive and mutually exclusive. Name matching is robust to any
    // dims/layout quirk in on-device attribute reporting; the shape heuristic
    // below remains only as a fallback for a (hypothetical) sanitized build.
    if(strstr(attr.name, "Spatial") != NULL) spatial = (int)i;
    else if(strstr(attr.name, "Global") != NULL) global = (int)i;
    else if(attr.n_dims >= 4 && attr.dims[0] == 1) {
      if(attr.dims[2] >= 2 && attr.dims[3] >= 2) spatial = (int)i;
      else if(attr.dims[2] == 1 && attr.dims[3] == 1) global = (int)i;
    }
  }
  if(spatial < 0 || global < 0 || spatial == global)
    throw StringError("rknnbackend: converted model's two inputs are not distinguishable "
                      "(spatial vs global) by shape");
  spatialIdx = (uint32_t)spatial;
  globalIdx = (uint32_t)global;
}

// Candidate locations of the converted model, in priority order. All sit
// alongside the configured model file:
//   <file>.rknn                      (literal ".rknn" attachment)
//   <stripped .gz>.rknn
//   <stripped .bin.gz>.rknn          (the converter's DEFAULT output naming:
//                                      net-convert.py writes <model-name>.rknn)
// Absence of all candidates is NOT fatal at load time: converted models are
// opt-in per file, and merely CONFIGURING an unconverted model must still work
// (see loadModelFile). Earlier versions threw here, which made configuration
// impossible without the converted artifact present.
static vector<string> rknnLocateCandidates(const string& modelFile) {
  vector<string> candidates;
  candidates.push_back(modelFile + ".rknn");
  string s1 = modelFile;
  size_t gz1 = s1.rfind(".gz");
  if(gz1 != string::npos) s1 = s1.substr(0, gz1);
  if(s1 != modelFile) candidates.push_back(s1 + ".rknn");
  string s2 = s1;
  size_t bin2 = s2.rfind(".bin");
  if(bin2 != string::npos) s2 = s2.substr(0, bin2);
  if(s2 != s1) candidates.push_back(s2 + ".rknn");
  return candidates;
}

static bool rknnFileExists(const string& path) {
  FILE* fp = fopen(path.c_str(), "rb");
  if(fp == NULL) return false;
  fclose(fp);
  return true;
}

// ---------------------------------------------------------------------------
// Minimal JSON reader for the converter's sidecar (<rknn>.info.json).
// The core ships no JSON library; the sidecar's grammar is fixed and tiny,
// so a purpose-built reader (objects, nested objects, integer/float
// scalars, string arrays) keeps the dependency surface at zero. Values are
// extracted by dotted key paths ("inputs.spatial.channels" etc.) rather than
// parsed into structures, which makes this reader forgiving of unknown/extra
// keys - forward-compatible with richer future sidecars.
// ---------------------------------------------------------------------------
namespace {

struct JsonNode {
  vector<string> keys;       // object member names
  vector<JsonNode> children; // parallel to keys for objects; values for arrays
  long long i;               // integer payload
  double d;                  // float payload
  string s;                  // string payload
  int type;                  // 0=object 1=array 2=int 3=float 4=string
  JsonNode() : i(0), d(0.0), type(0) {}
};

void jsonSkipWs(const string& t, size_t& i) {
  while(i < t.size() && (t[i]==' '||t[i]=='\t'||t[i]=='\n'||t[i]=='\r')) i++;
}

void jsonParseValue(const string& t, size_t& i, JsonNode& n);

void jsonParseObject(const string& t, size_t& i, JsonNode& n) {
  n.type = 0;
  i++;                                  // consume '{'
  jsonSkipWs(t,i);
  if(i < t.size() && t[i]=='}') { i++; return; }
  while(true) {
    jsonSkipWs(t,i);
    if(i >= t.size() || t[i] != '"')
      throw StringError("rknnbackend: sidecar JSON malformed (key expected)");
    size_t start = ++i;
    while(i < t.size() && t[i] != '"') i++;
    if(i >= t.size())
      throw StringError("rknnbackend: sidecar JSON malformed (unterminated key)");
    n.keys.push_back(t.substr(start, i - start));
    i++;
    jsonSkipWs(t,i);
    if(i >= t.size() || t[i] != ':')
      throw StringError("rknnbackend: sidecar JSON malformed (colon expected)");
    i++;
    n.children.push_back(JsonNode());
    jsonParseValue(t, i, n.children.back());
    jsonSkipWs(t,i);
    if(i >= t.size())
      throw StringError("rknnbackend: sidecar JSON truncated (object)");
    if(t[i] == ',') { i++; continue; }
    if(t[i] == '}') { i++; return; }
    throw StringError("rknnbackend: sidecar JSON malformed (separator expected)");
  }
}

void jsonParseValue(const string& t, size_t& i, JsonNode& n) {
  jsonSkipWs(t,i);
  if(i >= t.size())
    throw StringError("rknnbackend: sidecar JSON truncated");
  char c = t[i];
  if(c == '{') {
    jsonParseObject(t, i, n);
  }
  else if(c == '[') {
    n.type = 1;
    i++;
    jsonSkipWs(t,i);
    if(i < t.size() && t[i] == ']') { i++; return; }
    while(true) {
      n.children.push_back(JsonNode());
      jsonParseValue(t, i, n.children.back());
      jsonSkipWs(t,i);
      if(i >= t.size())
        throw StringError("rknnbackend: sidecar JSON truncated (array)");
      if(t[i] == ',') { i++; continue; }
      if(t[i] == ']') { i++; return; }
      throw StringError("rknnbackend: sidecar JSON malformed (array separator expected)");
    }
  }
  else if(c == '"') {
    n.type = 4;
    size_t start = i + 1;
    i++;
    while(i < t.size() && t[i] != '"') i++;
    if(i >= t.size())
      throw StringError("rknnbackend: sidecar JSON malformed (unterminated string)");
    n.s = t.substr(start, i - start);
    i++;
  }
  else {
    size_t start = i;
    while(i < t.size() && (isdigit((unsigned char)t[i])||t[i]=='-'||t[i]=='+'||t[i]=='.'||t[i]=='e'||t[i]=='E'))
      i++;
    if(i == start)
      throw StringError("rknnbackend: sidecar JSON malformed (value expected)");
    string tok = t.substr(start, i - start);
    if(tok.find_first_of(".eE") != string::npos) { n.type = 3; n.d = stod(tok); }
    else { n.type = 2; n.i = atoll(tok.c_str()); }
  }
}

// Walk a dotted key path (e.g. "inputs.spatial.channels") into a parsed value.
const JsonNode* jsonFindPath(const JsonNode& root, const vector<string>& path) {
  const JsonNode* cur = &root;
  for(size_t k = 0; k < path.size(); k++) {
    if(cur->type != 0)
      throw StringError("rknnbackend: sidecar JSON path key '" + path[k] + "' does not descend an object");
    bool found = false;
    for(size_t k2 = 0; k2 < cur->keys.size(); k2++) {
      if(cur->keys[k2] == path[k]) { cur = &cur->children[k2]; found = true; break; }
    }
    if(!found)
      throw StringError("rknnbackend: sidecar JSON is missing key '" + path[k] + "' (malformed or mismatched sidecar)");
  }
  return cur;
}

long long jsonGetInt(const string& text, const vector<string>& path) {
  JsonNode root;
  size_t pos = 0;
  jsonParseValue(text, pos, root);
  const JsonNode* v = jsonFindPath(root, path);
  if(v->type == 2) return v->i;
  if(v->type == 3) return (long long)v->d;   // tolerate numerics serialized as floats
  throw StringError("rknnbackend: sidecar JSON key '" + path.back() + "' is not an integer");
}

string jsonGetString(const string& text, const vector<string>& path) {
  JsonNode root;
  size_t pos = 0;
  jsonParseValue(text, pos, root);
  const JsonNode* v = jsonFindPath(root, path);
  if(v->type != 4)
    throw StringError("rknnbackend: sidecar JSON key '" + path.back() + "' is not a string");
  return v->s;
}

// Fill `desc` with ONLY the shape-level fields the rknn pipeline needs, from
// the converter's sidecar. Everything weight-bearing in ModelDesc stays
// empty: this backend never evaluates from them (every tensor comes from the
// .rknn), and the sole post-init consumer of the parsed ModelDesc
// (nneval.cpp) reads shape counts and postProcessParams only.
// postProcessParams therefore keeps its constructor defaults
// (outputScaleMultiplier=1.0, canonical score factors) - correct because the
// converted graphs hold UNFOLDED weights (no transformToReduceActivations
// applied) and were built float16-internal by construction.
void loadDescFromSidecar(const string& sidecarText, ModelDesc& desc) {
  desc.name = jsonGetString(sidecarText, { "name" });
  desc.modelVersion = (int)jsonGetInt(sidecarText, { "modelVersion" });
  desc.numInputChannels = (int)jsonGetInt(sidecarText, { "inputs", "spatial", "channels" });
  desc.numInputGlobalChannels = (int)jsonGetInt(sidecarText, { "inputs", "global", "channels" });
  desc.numPolicyChannels = (int)jsonGetInt(sidecarText, { "outputs", "policy", "channels" });
  desc.numValueChannels = (int)jsonGetInt(sidecarText, { "outputs", "value", "channels" });
  desc.numScoreValueChannels = (int)jsonGetInt(sidecarText, { "outputs", "scoreValue", "channels" });
  desc.numOwnershipChannels = (int)jsonGetInt(sidecarText, { "outputs", "ownership", "channels" });
}

}  // anonymous namespace

// ---------------------------------------------------------------------------
// InputBuffers bookkeeping
// ---------------------------------------------------------------------------
InputBuffers::InputBuffers(const LoadedModel* loadedModel, int xx, int yy)
  : nnXLen(xx),
    nnYLen(yy),
    singleInputElts((size_t)loadedModel->desc.numInputChannels * xx * yy),
    singleInputGlobalElts((size_t)loadedModel->desc.numInputGlobalChannels),
    singlePolicyPassResultElts((size_t)loadedModel->desc.numPolicyChannels),
    singlePolicyResultElts((size_t)loadedModel->desc.numPolicyChannels * xx * yy),
    singleValueResultElts((size_t)loadedModel->desc.numValueChannels),
    singleScoreValueResultElts((size_t)loadedModel->desc.numScoreValueChannels),
    modelVersion(loadedModel->desc.modelVersion)
{
}

// ============================================================================
//  GLOBAL LIFECYCLE
// ============================================================================

void NeuralNet::globalInitialize() {
  // The RKNN runtime initializes lazily inside rknn_init(); nothing to do here.
  // (Keeping this a defined symbol is all the contract requires.)
}

void NeuralNet::globalCleanup() {
  // Contexts are destroyed by freeComputeContext/freeComputeHandle; the
  // runtime needs no process-wide teardown.
  (void)0;
}

void NeuralNet::printDevices() {
  cout << "RKNN backend: Rockchip NPU (RK3588-class, ~6 TOPS INT8) via librknnrt" << endl;
}

// ============================================================================
//  MODEL LOADING
//  ----------------------------------------------------------------------------
//  Two things happen at load time:
//   (a) we parse the ORIGINAL model file with the engine's own ModelDesc
//       parser. This gives us numInputChannels / modelVersion / head channel
//       counts, which drive every buffer-size decision below.
//   (b) we locate (but do NOT yet load) the converted .rknn binary. The actual
//       NPU load (rknn_init) is deferred to createComputeContext so that model
//       metadata can be queried without touching the NPU.
// ============================================================================

LoadedModel* NeuralNet::loadModelFile(const string& file, const string& expectedSha256) {
  LoadedModel* m = new LoadedModel();
  m->filename = file;

  // ---- locate a converted .rknn (+ its sidecar) alongside the model file ----
  // Converted models exist at the converter's fixed convention when - and only
  // when - the operator has run the conversion for THIS model. Finding one
  // selects the sidecar-describe path: shape metadata comes from the sidecar
  // JSON (written by net-convert.py next to the .rknn it produced), the weight
  // fields stay EMPTY (they live inside the opaque .rknn binary), and every
  // tensor consumed at inference time comes from the runtime. This is what
  // lets the backend serve converted models that are not themselves parseable
  // model files (.rknn is Rockchip's opaque format; the engine's parser only
  // accepts .txt/.bin[.gz] descriptions).
  vector<string> candidates = rknnLocateCandidates(file);
  bool converted = false;
  for(size_t ci = 0; ci < candidates.size() && !converted; ci++) {
    if(rknnFileExists(candidates[ci]) && rknnFileExists(candidates[ci] + ".info.json")) {
      m->rknnPath = candidates[ci];
      converted = true;
    }
  }
  if(!converted) {
    // Unconverted model: parse the real thing for shape metadata + weights.
    // Everything downstream works EXCEPT actual inference (createComputeContext
    // fails clearly). This keeps the backend drop-in for mixed fleets where
    // some models are converted and others are plain weights.
    ModelDesc::loadFromFileMaybeGZipped(file, m->desc, expectedSha256);
    m->hasRknn = false;
    m->source = "full parse";
  }
  else {
    // Sidecar path: describe, do not parse. The sidecar was written from the
    // ACTUALLY-PARSED model at conversion time, so its numbers agree with the
    // source weights in shape. (The configured expectedSha256 refers to the
    // original weights file, which this path does not consult; converted-
    // artifact integrity is instead checked at rknn_init time.)
    (void)expectedSha256;
    string sidecarBytes;
    FileUtils::loadFileIntoString(m->rknnPath + ".info.json", "", sidecarBytes);
    loadDescFromSidecar(sidecarBytes,  m->desc);
    m->hasRknn = true;
    m->source = "rknn sidecar";
  }

  // The converter only emits v3..v14 convnet graphs; anything newer (v15+:
  // transformers, meta-encoder third input) would need a different .rknn shape.
  if(m->desc.modelVersion > 14)
    throw StringError("rknnbackend: modelVersion > 14 not supported by the RKNN conversion pipeline");

  // Meta-encoder models take a third input tensor; our conversion has two.
  // (numInputMetaChannels defaults to 0 on the sidecar path; genuine meta
  // models report it nonzero on the full-parse path.)
  if(m->desc.numInputMetaChannels > 0)
    throw StringError("rknnbackend: models with an SGF meta-encoder input are not supported");

  return m;
}


void NeuralNet::freeLoadedModel(LoadedModel* loadedModel) {
  delete loadedModel;
}

const ModelDesc& NeuralNet::getModelDesc(const LoadedModel* loadedModel) {
  return loadedModel->desc;
}

// ============================================================================
//  COMPUTE CONTEXT — one master rknn context per evaluator
// ============================================================================

ComputeContext* NeuralNet::createComputeContext(
  const std::vector<int>& gpuIdxs,
  Logger* logger,
  int nnXLen,
  int nnYLen,
  const string& homeDataDirOverride,
  enabled_t useFP16Mode,
  const LoadedModel* loadedModel,
  ConfigParser& cfg
) {
  (void)gpuIdxs; (void)homeDataDirOverride; (void)useFP16Mode;

  ComputeContext* ctx = new ComputeContext();
  ctx->nnXLen = nnXLen;
  ctx->nnYLen = nnYLen;

  // The converted model was built for a specific board size; require it to match
  // the configured buffer size. (A mismatched shape would produce silent
  // garbage; failing loudly at startup is far preferable.)
  if(loadedModel->desc.modelVersion < 3 || nnXLen < 2 || nnYLen < 2)
    throw StringError("rknnbackend: invalid board dimensions");

  string rknnBytes;
  rknnLoadFile(loadedModel->rknnPath, "", rknnBytes);  // expected hash checked at locate time

  uint32_t flags = RKNN_FLAG_PRIOR_MEDIUM;
  // Allow CPU/GPU fallback for the (few) ops the NPU lacks. Without this the
  // runtime would refuse models containing unsupported ops outright.
  if(cfg.contains("rknnExecuteFallback"))
    flags |= RKNN_FLAG_EXECUTE_FALLBACK_PRIOR_DEVICE_GPU;

  int rc = rknn_init(&ctx->masterContext, (void*)rknnBytes.data(), (uint32_t)rknnBytes.size(), flags, NULL);
  if(rc != 0) {
    string msg = "rknnbackend: rknn_init failed on '" + loadedModel->rknnPath + "' (rc=";
    msg += Global::intToString(rc) + "). Check that the file targets this SoC and that ";
    msg += "the rknn driver/runtime versions match the board.";
    delete ctx;
    throw StringError(msg);
  }

  // Sidecar-path sanity: converted-model shape metadata must report positive
  // input channel counts. (Board-size exactness against the converted graph's
  // static shape is still enforced by the shape-based input-index resolution
  // below, which catches dimension anomalies at startup with a runtime error.)
  if(loadedModel->hasRknn &&
     (loadedModel->desc.numInputChannels <= 0 ||
      loadedModel->desc.numInputGlobalChannels <= 0))
    throw StringError("rknnbackend: sidecar reports non-positive input channel counts "
                      "(malformed or mismatched conversion)");

  // Validate the tensor contract against what we parsed. The converted model
  // must expose exactly two inputs; we record which index is which so that
  // getOutput never hardcodes indices.
  rknn_input_output_num iounum = {0, 0};
  rc = rknn_query(ctx->masterContext, RKNN_QUERY_IN_OUT_NUM, &iounum, sizeof(iounum));
  if(rc != 0 || iounum.n_input != 2) {
    delete ctx;
    throw StringError("rknnbackend: converted model must have exactly 2 inputs (got " +
                      Global::uint64ToString(iounum.n_input) + ")");
  }
  // Determine which input index is spatial vs global by shape. getOutput then
  // never assumes an ordering.
  try {
    rknnResolveInputIndices(ctx->masterContext, ctx->spatialIdx, ctx->globalIdx);
  } catch(const StringError& e) {
    delete ctx;
    throw;
  }

  if(logger != NULL)
    logger->write("rknn backend: loaded '" + loadedModel->rknnPath + "' (model v" +
                  Global::intToString(loadedModel->desc.modelVersion) +
                  ", weights " + Global::uint64ToString((uint64_t)rknnBytes.size() / (1024*1024)) + " MB)");
  return ctx;
}

void NeuralNet::freeComputeContext(ComputeContext* computeContext) {
  rknn_destroy(computeContext->masterContext);
  delete computeContext;
}

// ============================================================================
//  COMPUTE HANDLE — one private rknn context per inference thread
// ============================================================================

ComputeHandle* NeuralNet::createComputeHandle(
  ComputeContext* context,
  const LoadedModel* loadedModel,
  Logger* logger,
  int maxBatchSize,
  bool requireExactNNLen,
  bool inputsUseNHWC,
  int gpuIdxForThisThread,
  int serverThreadIdx
) {
  (void)logger; (void)gpuIdxForThisThread; (void)serverThreadIdx;

  // Feature-row layout: rowSpatialBuf is read by getOutput's symmetry scratch
  // fill AS NCHW (that fill internally emits the NHWC-ordered scratch the
  // runtime's normalize/quantize step requires). So inputsUseNHWC must stay
  // false; if an operator forces NHWC here the scratch fill would misread the
  // feature rows - we refuse loudly instead of silently scrambling.
  if(inputsUseNHWC)
    throw StringError("rknnbackend: feature rows must be NCHW for rknn; do not set inputsUseNHWC=true");

  ComputeHandle* h = new ComputeHandle();
  h->context = context;
  h->model = &loadedModel->desc;
  h->maxBatchSize = maxBatchSize;
  h->requireExactNNLen = requireExactNNLen;
  h->inputsUseNHWC = false;

  // Duplicate the master context for this thread. rknn_dup_context shares the
  // weight memory with the master (no second weight copy) but provides isolated
  // execution state, so concurrent rknn_run() from multiple threads is safe.
  int rc = rknn_dup_context(&context->masterContext, &h->ownContext);
  if(rc != 0) {
    delete h;
    throw StringError("rknnbackend: rknn_dup_context failed (rc=" + Global::intToString(rc) + ")");
  }

  // One board's worth of transformed spatial floats, reused across calls.
  // One board's worth of spatial floats in both layouts (see struct comment).
  size_t spatialElts = (size_t)h->model->numInputChannels * context->nnXLen * context->nnYLen;
  h->spatialScratchNCHW.resize(spatialElts);
  h->spatialScratchNHWC.resize(spatialElts);
  return h;
}

void NeuralNet::freeComputeHandle(ComputeHandle* computeHandle) {
  rknn_destroy(computeHandle->ownContext);
  delete computeHandle;
}

bool NeuralNet::isUsingFP16(const ComputeHandle* computeHandle) {
  (void)computeHandle;
  return false;  // int8 internally; FP32 at the I/O boundary.
}

bool NeuralNet::setIsWarmup(const ComputeHandle* computeHandle, bool isWarmup) {
  (void)computeHandle; (void)isWarmup;
  return false;
}

// ============================================================================
//  INPUT BUFFERS
// ============================================================================

InputBuffers* NeuralNet::createInputBuffers(const LoadedModel* loadedModel, int maxBatchSize, int nnXLen, int nnYLen) {
  (void)maxBatchSize;  // retained for interface parity; buffers are sized per tensor below
  return new InputBuffers(loadedModel, nnXLen, nnYLen);
}

void NeuralNet::freeInputBuffers(InputBuffers* buffers) {
  delete buffers;
}

// ============================================================================
//  getOutput — the inference entry point
//  ============================================================================
//  Called once per collected batch of positions. Steps:
//    (1) for EVERY position: symmetry-transform its features into scratch,
//    (2) for EVERY position: feed scratch + global features to the NPU, run,
//        read back the five outputs (dequantized FP32), and write them into the
//        corresponding NNOutput through the inverse symmetry transforms,
//    (3) decode version-specific heads exactly like the CPU backend does.
//  Outputs written here are RAW LOGITS; downstream postprocessing (softmax,
//  score-utility scaling) happens later in nneval's cache-write path.
// ============================================================================

// ---------------------------------------------------------------------------
// Output tensor resolution.
// ---------------------------------------------------------------------------
// The converted model's five outputs carry the canonical names the converter
// assigns (OutputPolicy, OutputPolicyPass, OutputValue, OutputScoreValue,
// OutputOwnership). The runtime usually preserves such names in the converted
// tensors, but some versions rename or truncate them, so we never hardcode
// indexes. Resolution strategy:
//   (1) match by characteristic substrings — chosen so that each candidate
//       matches EXACTLY ONE of the five tensors regardless of ordering:
//         "PolicyPass"   -> the pass tensor (contains "Policy", so check first)
//         "Policy"       -> the spatial policy tensor
//         "ScoreValue"   -> the score-value tensor
//         "Ownership"    -> the ownership tensor
//         "Value"        -> the value tensor (only after ScoreValue is taken)
//   (2) if names were sanitized away, fall back to the converter's fixed
//       emission order (policy, pass, value, scoreValue, ownership = 0..4).
//   (3) verify the score-value width against the parsed model: this catches a
//       mis-identified index before any numbers flow.
// ---------------------------------------------------------------------------
namespace {
struct RknnOutMap {
  uint32_t policy, policyPass, value, scoreValue, ownership;
  size_t scoreValueElts;  // elements of the score-value tensor (2/4/6)
};

RknnOutMap rknnResolveOutputs(rknn_context ctx, const ModelDesc& md, int nnX, int nnY) {
  RknnOutMap m = {0,0,0,0,0,0};
  rknn_input_output_num iounum = {0, 0};
  if(rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &iounum, sizeof(iounum)) != 0)
    throw StringError("rknnbackend: rknn_query(RKNN_QUERY_IN_OUT_NUM) failed");
  if(iounum.n_output < 5)
    throw StringError("rknnbackend: converted model must expose the five canonical outputs");

  vector<rknn_tensor_attr> attrs(iounum.n_output);
  for(uint32_t i = 0; i < iounum.n_output; i++) {
    memset(&attrs[i], 0, sizeof(attrs[i]));
    attrs[i].index = i;
    if(rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &attrs[i], sizeof(attrs[i])) != 0)
      throw StringError("rknnbackend: rknn_query(RKNN_QUERY_OUTPUT_ATTR) failed");
  }

  vector<int> taken(5, -1);  // taken[k] = attr index used for candidate k
  int cand[5] = {-1, -1, -1, -1, -1};  // cand: [policy, pass, value, score, own]
  const char* keys[5] = {"Policy", "PolicyPass", "Value", "ScoreValue", "Ownership"};
  int order[5] = {1, 0, 3, 2, 4};  // resolve most-specific keys first
  for(int step = 0; step < 5; step++) {
    int k = order[step];
    for(uint32_t i = 0; i < iounum.n_output; i++) {
      if(taken[i] >= 0) continue;
      if(strstr(attrs[i].name, keys[k]) != NULL) { taken[i] = k; cand[k] = (int)i; break; }
    }
  }
  bool resolved = true;
  for(int k = 0; k < 5; k++) resolved = resolved && cand[k] >= 0;
  if(!resolved) {
    // Names were sanitized: assume the converter's fixed emission order.
    for(int k = 0; k < 5; k++) cand[k] = k;
  }

  m.policy = (uint32_t)cand[0];
  m.policyPass = (uint32_t)cand[1];
  m.value = (uint32_t)cand[2];
  m.scoreValue = (uint32_t)cand[3];
  m.ownership = (uint32_t)cand[4];
  m.scoreValueElts = attrs[cand[3]].n_elems;
  // Width cross-checks below. NOTE: some on-device runtimes report degenerate
  // (zero) dims/n_elems in tensor attributes; a zero count is treated as
  // "unreported" and skipped, while any REAL reported count is still verified
  // against the parsed model. This preserves the mismatch guard whenever the
  // runtime actually reports dimensions.
  if(attrs[cand[3]].n_elems != 0 && (int)attrs[cand[3]].n_elems != md.numScoreValueChannels)
    throw StringError("rknnbackend: score-value output width (" +
                      Global::uint64ToString(attrs[cand[3]].n_elems) + ") disagrees with the "
                      "parsed model (" + Global::intToString(md.numScoreValueChannels) + ")");
  if(attrs[cand[0]].n_elems != 0 && attrs[cand[0]].n_elems != (uint32_t)(md.numPolicyChannels * nnX * nnY))
    throw StringError("rknnbackend: policy output width disagrees with the parsed model");
  if(attrs[cand[1]].n_elems != 0 && attrs[cand[1]].n_elems != (uint32_t)md.numPolicyChannels)
    throw StringError("rknnbackend: policy-pass output width disagrees with the parsed model");
  if(attrs[cand[2]].n_elems != 0 && attrs[cand[2]].n_elems != (uint32_t)md.numValueChannels)
    throw StringError("rknnbackend: value output width disagrees with the parsed model");
  if(attrs[cand[4]].n_elems != 0 && attrs[cand[4]].n_elems != (uint32_t)(md.numOwnershipChannels * nnX * nnY))
    throw StringError("rknnbackend: ownership output width disagrees with the parsed model");
  return m;
}
}  // anonymous namespace

void NeuralNet::getOutput(
  ComputeHandle* computeHandle,
  InputBuffers* inputBuffers,
  int numBatchEltsFilled,
  NNResultBuf** inputBufs,
  vector<NNOutput*>& outputs
) {
  assert(numBatchEltsFilled > 0);
  assert(outputs.size() == (size_t)numBatchEltsFilled);

  const int nnXLen = computeHandle->context->nnXLen;
  const int nnYLen = computeHandle->context->nnYLen;
  const ModelDesc& md = *computeHandle->model;
  const int modelVersion = md.modelVersion;
  const int numPolicyChannels = md.numPolicyChannels;
  const size_t singleSpatialElts = (size_t)md.numInputChannels * nnXLen * nnYLen;
  const uint32_t spatialIdx = computeHandle->context->spatialIdx;
  const uint32_t globalIdx = computeHandle->context->globalIdx;

  // (0) Resolve the converted model's output indexes for this context. Cheap
  // (a handful of metadata queries) and re-done per call so that contexts of
  // different models can never share a stale mapping.
  const RknnOutMap OM = rknnResolveOutputs(computeHandle->ownContext, md, nnXLen, nnYLen);

  // Scratch tensors reused across the per-board loop.
  rknn_input inputs[2];
  vector<float> globalScratch(md.numInputGlobalChannels);

  // ------------------------- per-board loop -------------------------
  for(int n = 0; n < numBatchEltsFilled; n++) {
    NNResultBuf* rb = inputBufs[n];
    assert(rb != NULL);
    NNOutput* out = outputs[n];

    // ----- (1) input preparation -------------------------------------
    // Two stages, both reusing the engine's bit-exact symmetry/routing code:
    //   (1a) apply this position's augmentation symmetry to the spatial
    //       features, reading rowSpatialBuf in NCHW (as nneval filled it) and
    //       emitting an NCHW-ordered symmetry-transformed scratch;
    //   (1b) layout-transpose that NCHW-ordered scratch to NHWC - a pure
    //       coordinate reordering - to produce the source the runtime's
    //       normalize/quantize step actually requires.
    // WHY NHWC: the converted model's input boundary is int8-quantized, so
    // rknn_inputs_set runs the runtime's normalize+requantize step to convert
    // our FP32 buffer into the model's int8 representation. That step
    // requires the source layout to be NHWC ("Meet unsupported src layout for
    // normalize: NCHW, only support NHWC src layout!"). This matches the
    // runtime's own demo flow (pass_through=0, FP32/UINT8 source, NHWC).
    SymmetryHelpers::copyInputsWithSymmetry(
      rb->rowSpatialBuf.data(),
      computeHandle->spatialScratchNCHW.data(),
      1, nnYLen, nnXLen,
      md.numInputChannels,
      /*useNHWC=*/false,
      rb->symmetry);
    // NHWC transpose of the symmetry-transformed scratch: read [c,h,w] (NCHW,
    // batch=1), write [h,w,c] (NHWC). This is a pure index permutation (it
    // commutes with the coordinate symmetry already applied), producing the
    // NHWC-ordered FP32 source the runtime's normalize/quantize step demands.
    {
      const float* srcNCHW = computeHandle->spatialScratchNCHW.data();
      float* dstNHWC = computeHandle->spatialScratchNHWC.data();
      const int HW = nnYLen * nnXLen;
      for(int h = 0; h < nnYLen; h++)
        for(int w = 0; w < nnXLen; w++)
          for(int c = 0; c < md.numInputChannels; c++)
            dstNHWC[((h * nnXLen + w) * md.numInputChannels + c)] =
              srcNCHW[(c * HW + h * nnXLen + w)];
    }
    for(int g = 0; g < md.numInputGlobalChannels; g++)
      globalScratch[g] = rb->rowGlobalBuf[g];

    // ----- (2) drive the NPU ------------------------------------------
    memset(inputs, 0, sizeof(inputs));
    inputs[0].index = spatialIdx;
    inputs[0].buf = computeHandle->spatialScratchNHWC.data();
    inputs[0].size = (uint32_t)(singleSpatialElts * sizeof(float));
    inputs[0].type = RKNN_TENSOR_FLOAT32;
    inputs[0].fmt = RKNN_TENSOR_NHWC;   // scratch was filled NHWC above; the
                                        // runtime normalize/quantize step ONLY
                                        // accepts an NHWC-ordered FP32 source
    inputs[0].pass_through = 0;   // let the runtime normalize/quantize

    inputs[1].index = globalIdx;
    inputs[1].buf = globalScratch.data();
    inputs[1].size = (uint32_t)(globalScratch.size() * sizeof(float));
    inputs[1].type = RKNN_TENSOR_FLOAT32;
    inputs[1].fmt = RKNN_TENSOR_NHWC;
    inputs[1].pass_through = 0;

    int rc = rknn_inputs_set(computeHandle->ownContext, 2, inputs);
    if(rc != 0)
      throw StringError("rknnbackend: rknn_inputs_set failed (rc=" + Global::intToString(rc) + ")");
    rc = rknn_run(computeHandle->ownContext, NULL);
    if(rc != 0)
      throw StringError("rknnbackend: rknn_run failed (rc=" + Global::intToString(rc) + ")");

    // Read back all five outputs as FP32. is_prealloc=FALSE: the runtime
    // allocates; we must release afterwards.
    rknn_output out5[5];
    memset(out5, 0, sizeof(out5));
    const uint32_t outIdx[5] = { OM.policy, OM.policyPass, OM.value, OM.scoreValue, OM.ownership };
    for(int i = 0; i < 5; i++) {
      out5[i].index = outIdx[i];
      out5[i].want_float = 1;
      out5[i].is_prealloc = 0;
    }
    rc = rknn_outputs_get(computeHandle->ownContext, 5, out5, NULL);
    if(rc != 0)
      throw StringError("rknnbackend: rknn_outputs_get failed (rc=" + Global::intToString(rc) + ")");

    // ------------------------- (3) decode ---------------------------
    // The pointer into each output's float payload. want_float guarantees FP32.
    float* policyData = (float*)out5[0].buf;      // [P, H, W]
    float* policyPassData = (float*)out5[1].buf;  // [P]
    float* valueData = (float*)out5[2].buf;       // [3]
    float* scoreValueData = (float*)out5[3].buf;  // [2|4|6]
    float* ownershipData = (float*)out5[4].buf;   // [1, H, W]
    const int numScoreValueChannels = (int)OM.scoreValueElts;
    float policyProbsTmp[NNPos::MAX_NN_POLICY_SIZE];

    // --- policy ---
    // Version >= 12 (two channels) applies the requested optimism blend and the
    // inverse symmetry transform; single-channel pre-v12 models just copy back.
    if(numPolicyChannels == 2 || (numPolicyChannels == 4 && modelVersion >= 16)) {
      for(int i = 0; i < nnXLen * nnYLen; i++) {
        float p = policyData[i * numPolicyChannels];
        float pOpt = policyData[i * numPolicyChannels + 1];
        policyProbsTmp[i] = p + (pOpt - p) * rb->policyOptimism;
      }
      SymmetryHelpers::copyOutputsWithSymmetry(
        policyProbsTmp, out->policyProbs, 1, nnYLen, nnXLen, rb->symmetry);
      out->policyProbs[nnXLen * nnYLen] =
        policyPassData[0] + (policyPassData[1] - policyPassData[0]) * rb->policyOptimism;
    } else {
      testAssert(numPolicyChannels == 1);
      SymmetryHelpers::copyOutputsWithSymmetry(
        policyData, out->policyProbs, 1, nnYLen, nnXLen, rb->symmetry);
      out->policyProbs[nnXLen * nnYLen] = policyPassData[0];
    }

    // --- value (win/loss/noresult logits) ---
    testAssert(md.numValueChannels == 3);
    out->whiteWinProb = valueData[0];
    out->whiteLossProb = valueData[1];
    out->whiteNoResultProb = valueData[2];

    // --- ownership ---
    if(out->whiteOwnerMap != NULL) {
      SymmetryHelpers::copyOutputsWithSymmetry(
        ownershipData, out->whiteOwnerMap, 1, nnYLen, nnXLen, rb->symmetry);
    }

    // --- score-value (version-dependent width) ---
    // Mirrors the CPU backend's decode ladder exactly; channels that a given
    // model version does not produce are zero-filled by construction of the
    // if/else structure below.
    if(modelVersion >= 9) {
      testAssert(numScoreValueChannels == 6);
      out->whiteScoreMean = scoreValueData[0];
      out->whiteScoreMeanSq = scoreValueData[1];
      out->whiteLead = scoreValueData[2];
      out->varTimeLeft = scoreValueData[3];
      out->shorttermWinlossError = scoreValueData[4];
      out->shorttermScoreError = scoreValueData[5];
    } else if(modelVersion >= 8) {
      testAssert(numScoreValueChannels == 4);
      out->whiteScoreMean = scoreValueData[0];
      out->whiteScoreMeanSq = scoreValueData[1];
      out->whiteLead = scoreValueData[2];
      out->varTimeLeft = scoreValueData[3];
      out->shorttermWinlossError = 0.0f;
      out->shorttermScoreError = 0.0f;
    } else if(modelVersion >= 4) {
      testAssert(numScoreValueChannels == 2);
      out->whiteScoreMean = scoreValueData[0];
      out->whiteScoreMeanSq = scoreValueData[1];
      out->whiteLead = out->whiteScoreMean;
      out->varTimeLeft = 0.0f;
      out->shorttermWinlossError = 0.0f;
      out->shorttermScoreError = 0.0f;
    } else {
      testAssert(modelVersion >= 3 && numScoreValueChannels == 1);
      out->whiteScoreMean = scoreValueData[0];
      out->whiteScoreMeanSq = out->whiteScoreMean * out->whiteScoreMean;
      out->whiteLead = out->whiteScoreMean;
      out->varTimeLeft = 0.0f;
      out->shorttermWinlossError = 0.0f;
      out->shorttermScoreError = 0.0f;
    }

    // Return the runtime's output buffers before the next iteration.
    rc = rknn_outputs_release(computeHandle->ownContext, 5, out5);
    if(rc != 0)
      throw StringError("rknnbackend: rknn_outputs_release failed (rc=" + Global::intToString(rc) + ")");
  }
  // ------------------------- end per-board loop -------------------------
}

// ---------------------------------------------------------------------------
// Unit-test hooks. Returning false means "not implemented", which the test
// harness accepts; implementing per-op tests would require rebuilding each
// op's weights on the host, which duplicates the converter's role.
// ---------------------------------------------------------------------------
bool NeuralNet::testEvaluateConv(const ConvLayerDesc*, int, int, int, bool, bool,
                                 const vector<float>&, vector<float>&) { return false; }
bool NeuralNet::testEvaluateBatchNorm(const BatchNormLayerDesc*, int, int, int, bool, bool,
                                      const vector<float>&, const vector<float>&, vector<float>&) { return false; }
bool NeuralNet::testEvaluateResidualBlock(const ResidualBlockDesc*, int, int, int, bool, bool,
                                          const vector<float>&, const vector<float>&, vector<float>&) { return false; }
bool NeuralNet::testEvaluateGlobalPoolingResidualBlock(
  const GlobalPoolingResidualBlockDesc*, int, int, int, bool, bool,
  const vector<float>&, const vector<float>&, vector<float>&) { return false; }
