#include "node-api.hpp"
#define ORT_API_MANUAL_INIT
#include "vision.hpp"
#include <filesystem>
#include <mutex>
#include <onnxruntime_cxx_api.h>
namespace fs = std::filesystem;
using Dims = std::vector<int64_t>;

struct Model {
  Ort::Session session{nullptr};
  std::vector<S> inputs, outputs;
  Dims shape;
};

static Ort::Env &runtime(const fs::path &file) {
  static std::once_flag first;
  static std::unique_ptr<Ort::Env> ctx;
  std::call_once(first, [&] {
    if (!file.is_absolute())
      throw std::runtime_error("An absolute ONNX Runtime path is required");
#ifdef _WIN32
    auto h = LoadLibraryExW(file.c_str(), nullptr,
                            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    auto api = h ? reinterpret_cast<decltype(&OrtGetApiBase)>(
                       GetProcAddress(h, "OrtGetApiBase"))
                 : nullptr;
#else
 auto h=dlopen(file.c_str(),RTLD_NOW|RTLD_LOCAL);
 auto api=h?reinterpret_cast<decltype(&OrtGetApiBase)>(dlsym(h,"OrtGetApiBase")):nullptr;
#endif
    if (!api)
      throw std::runtime_error(
          "Cannot open the installed ONNX Runtime shared library");
    auto table = api()->GetApi(ORT_API_VERSION);
    if (!table)
      throw std::runtime_error("Incompatible ONNX Runtime API version");
    Ort::InitApi(table);
    ctx =
        std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "ImageAnalyzer");
  });
  return *ctx;
}

static const napi_type_tag modelTag = {0x05affb6812745b0cULL,
                                       0xdbe4a596119e7da1ULL};
static const napi_type_tag runTag = {0xc09a356e76e8240eULL,
                                     0xba19b7aa89ef0147ULL};
template <class T>
V handle(E e, std::shared_ptr<T> ptr, const napi_type_tag &tag) {
  auto holder = std::make_unique<std::shared_ptr<T>>(std::move(ptr));
  V v;
  ok(js::create_external(
      e, holder.get(),
      [](E, void *p, void *) { delete static_cast<std::shared_ptr<T> *>(p); },
      nullptr, &v));
  holder.release();
  ok(js::type_tag_object(e, v, &tag));
  return v;
}
template <class T>
std::shared_ptr<T> &unpack(E e, V v, const napi_type_tag &tag) {
  bool check = false;
  ok(js::check_object_type_tag(e, v, &tag, &check));
  if (!check)
    throw std::runtime_error("Incorrect native handle");
  void *p;
  ok(js::get_value_external(e, v, &p));
  return *static_cast<std::shared_ptr<T> *>(p);
}
V dimsOf(E e, const Dims &d) {
  V a = array(e, d.size());
  for (unsigned i = 0; i < d.size(); i++)
    set(e, a, i, num(e, double(d[i])));
  return a;
}
V namesOf(E e, const std::vector<S> &names) {
  V a = array(e, names.size());
  for (unsigned i = 0; i < names.size(); i++)
    set(e, a, i, str(e, names[i]));
  return a;
}
struct Task {
  E env;
  napi_async_work work = nullptr;
  napi_deferred promise = nullptr;
  napi_ref ref = nullptr;
  std::shared_ptr<Model> model;
  std::shared_ptr<Ort::RunOptions> options;
  fs::path dll, file, exportTo;
  S error;
  int threads = 4, level = 2;
  bool powerSaveEnabled = false;
  Dims dims;
  std::vector<Ort::Value> outputs;
  float *input = nullptr;
  size_t count = 0;
  explicit Task(E e) : env(e) {}
  ~Task() {
    if (ref)
      js::delete_reference(env, ref);
    if (work)
      js::delete_async_work(env, work);
  }
  void load() {
    auto &ort = runtime(dll);
    Ort::SessionOptions cfg;
    cfg.SetIntraOpNumThreads(threads);
    // Keep parallel inference. Stop spinning only after the last active Run returns.
    if (powerSaveEnabled)
      cfg.AddConfigEntry("session.force_spinning_stop", "1");
    cfg.SetLogSeverityLevel(level);
    cfg.SetGraphOptimizationLevel(exportTo.empty() ? ORT_ENABLE_ALL
                                                   : ORT_DISABLE_ALL);
    if (!exportTo.empty())
      cfg.SetOptimizedModelFilePath(exportTo.c_str());
    model = std::make_shared<Model>();
    auto &s = model->session;
    s = Ort::Session(ort, file.c_str(), cfg);
    if (s.GetInputCount() != 1 || !s.GetOutputCount())
      throw std::runtime_error("Expected a single image input");
    Ort::AllocatorWithDefaultOptions alloc;
    model->inputs.emplace_back(s.GetInputNameAllocated(0, alloc).get());
    auto type = s.GetInputTypeInfo(0);
    auto tensor = type.GetTensorTypeAndShapeInfo();
    if (tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
      throw std::runtime_error("Unsupported input dtype");
    model->shape = tensor.GetShape();
    for (size_t i = 0; i < s.GetOutputCount(); i++)
      model->outputs.emplace_back(s.GetOutputNameAllocated(i, alloc).get());
  }
  void infer() {
    auto memory =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor = Ort::Value::CreateTensor<float>(memory, input, count,
                                                  dims.data(), dims.size());
    const char *name = model->inputs[0].c_str();
    std::vector<const char *> names;
    for (auto &n : model->outputs)
      names.push_back(n.c_str());
    outputs = model->session.Run(*options, &name, &tensor, 1, names.data(),
                                 names.size());
  }
  V value() {
    E e = env;
    V result = object(e);
    if (!options) {
      put(e, result, "session", handle(e, model, modelTag));
      put(e, result, "inputNames", namesOf(e, model->inputs));
      put(e, result, "outputNames", namesOf(e, model->outputs));
      put(e, result, "shape", dimsOf(e, model->shape));
    } else {
      for (size_t i = 0; i < outputs.size(); i++) {
        auto &o = outputs[i];
        auto info = o.GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
          throw std::runtime_error("Unsupported model output tensor type");
        V t = object(e);
        put(e, t, "dims", dimsOf(e, info.GetShape()));
        put(e, t, "data",
            floats(e, o.GetTensorData<float>(), info.GetElementCount()));
        put(e, result, model->outputs[i].c_str(), t);
      }
    }
    return result;
  }
  static V enqueue(std::unique_ptr<Task> t) {
    E e = t->env;
    V response = object(e), promise;
    ok(js::create_promise(e, &t->promise, &promise));
    put(e, response, "result", promise);
    if (t->options)
      put(e, response, "token", handle(e, t->options, runTag));
    ok(js::create_async_work(
        e, nullptr, str(e, "ImageAnalyzer"),
        [](E, void *p) {
          auto self = static_cast<Task *>(p);
          try {
            if (self->options)
              self->infer();
            else
              self->load();
          } catch (const std::exception &ex) {
            self->error = ex.what();
          }
        },
        [](E e, napi_status status, void *p) {
          std::unique_ptr<Task> self(static_cast<Task *>(p));
          try {
            ok(status);
            if (!self->error.empty())
              throw std::runtime_error(self->error);
            ok(js::resolve_deferred(e, self->promise, self->value()));
          } catch (const std::exception &ex) {
            V msg, err;
            js::create_string_utf8(e, ex.what(), NAPI_AUTO_LENGTH, &msg);
            js::create_error(e, nullptr, msg, &err);
            js::reject_deferred(e, self->promise, err);
          }
        },
        t.get(), &t->work));
    ok(js::queue_async_work(e, t->work));
    t.release();
    return response;
  }
};

V loadModel(E env, Args args) {
  auto task = std::make_unique<Task>(env);
  task->dll = fs::u8path(stringOf(env, args[0]));
  task->file = fs::u8path(stringOf(env, args[1]));
  task->exportTo = fs::u8path(stringOf(env, args[2]));
  task->threads = integer(env, args[3], 64);
  task->level = integer(env, args[4], 4);
  ok(js::get_value_bool(env, args[5], &task->powerSaveEnabled));
  return Task::enqueue(std::move(task));
}
V runModel(E e, Args a) {
  auto t = std::make_unique<Task>(e);
  t->model = unpack<Model>(e, a[0], modelTag);
  if (!t->model)
    throw std::runtime_error("Model is closed");
  F32 data(e, a[1]);
  size_t count = 1;
  if (len(e, a[2]) > 8)
    throw std::runtime_error("Tensor rank too large");
  for (unsigned i = 0; i < len(e, a[2]); i++) {
    int d = integer(e, at(e, a[2], i));
    if (!d || count > data.n / d)
      throw std::runtime_error("Invalid tensor shape");
    count *= d;
    t->dims.push_back(d);
  }
  if (count != data.n)
    throw std::runtime_error("Tensor data length mismatch");
  t->count = count;
  t->input = data.p;
  t->options = std::make_shared<Ort::RunOptions>();
  ok(js::create_reference(e, a[1], 1, &t->ref));
  return Task::enqueue(std::move(t));
}
V terminate(E e, Args a) {
  auto opts = unpack<Ort::RunOptions>(e, a[0], runTag);
  if (opts)
    opts->SetTerminate();
  return none(e);
}
V release(E e, Args a) {
  unpack<Model>(e, a[0], modelTag).reset();
  return none(e);
}
NAPI_MODULE_INIT() {
  try {
    expose<6, loadModel>(env, exports, "load");
    expose<3, runModel>(env, exports, "run");
    expose<1, release>(env, exports, "release");
    expose<1, terminate>(env, exports, "terminate");
    addVision(env, exports);
  } catch (const std::exception &ex) {
    js::throw_error(env, nullptr, ex.what());
    return nullptr;
  }
  return exports;
}
