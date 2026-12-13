#pragma once
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#define NAPI_VERSION 8
#define NAPI_EXTERN
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <node_api.h>
#include <stdexcept>
#include <string>
#include <vector>

// Resolve the stable Node-API against the actual host. The Windows launcher
// gives each installed Node executable a version-specific filename.
#ifdef _WIN32
#define JS_API(fn)                                                             \
  static const auto fn = reinterpret_cast<decltype(&::napi_##fn)>(             \
      GetProcAddress(GetModuleHandleW(nullptr), "napi_" #fn))
#else
#define JS_API(fn) static const auto fn = &::napi_##fn
#endif
namespace js {
JS_API(get_cb_info);
JS_API(create_string_utf8);
JS_API(get_value_string_utf8);
JS_API(create_double);
JS_API(get_value_double);
JS_API(get_value_bool);
JS_API(create_object);
JS_API(create_array_with_length);
JS_API(set_named_property);
JS_API(get_named_property);
JS_API(set_element);
JS_API(get_element);
JS_API(get_array_length);
JS_API(get_typedarray_info);
JS_API(create_arraybuffer);
JS_API(create_typedarray);
JS_API(create_external);
JS_API(get_value_external);
JS_API(type_tag_object);
JS_API(check_object_type_tag);
JS_API(create_reference);
JS_API(delete_reference);
JS_API(create_promise);
JS_API(resolve_deferred);
JS_API(reject_deferred);
JS_API(create_error);
JS_API(throw_error);
JS_API(create_async_work);
JS_API(queue_async_work);
JS_API(delete_async_work);
JS_API(create_function);
JS_API(get_undefined);
} // namespace js
#undef JS_API

using V = napi_value;
using E = napi_env;
using S = std::string;
inline void ok(napi_status code) {
  if (code != napi_ok)
    throw std::runtime_error("Invalid native image argument or runtime state");
}
inline V str(E e, const S &s) {
  V v;
  ok(js::create_string_utf8(e, s.c_str(), s.size(), &v));
  return v;
}
inline S stringOf(E e, V v) {
  size_t n;
  ok(js::get_value_string_utf8(e, v, nullptr, 0, &n));
  S s(n, '\0');
  ok(js::get_value_string_utf8(e, v, s.data(), n + 1, &n));
  return s;
}
inline V num(E e, double n) {
  V v;
  ok(js::create_double(e, n, &v));
  return v;
}
inline double number(E e, V v) {
  double n;
  ok(js::get_value_double(e, v, &n));
  return n;
}
inline int integer(E e, V v, int limit = 100000000) {
  double n = number(e, v);
  if (!(n >= 0 && n <= limit && std::trunc(n) == n))
    throw std::runtime_error("Invalid image dimension or index");
  return static_cast<int>(n);
}
inline V object(E e) {
  V v;
  ok(js::create_object(e, &v));
  return v;
}
inline V array(E e, size_t n) {
  V v;
  ok(js::create_array_with_length(e, n, &v));
  return v;
}
inline V none(E e) {
  V v;
  ok(js::get_undefined(e, &v));
  return v;
}
inline unsigned len(E e, V a) {
  uint32_t n;
  ok(js::get_array_length(e, a, &n));
  return n;
}
inline V at(E e, V a, unsigned i) {
  V v;
  ok(js::get_element(e, a, i, &v));
  return v;
}
inline void set(E e, V a, unsigned i, V v) { ok(js::set_element(e, a, i, v)); }
inline void put(E e, V a, const char *k, V v) {
  ok(js::set_named_property(e, a, k, v));
}
inline V get(E e, V a, const char *k) {
  V v;
  ok(js::get_named_property(e, a, k, &v));
  return v;
}
template <class T> struct Data {
  size_t n;
  T *p;
  Data(E e, V v) {
    napi_typedarray_type ty;
    void *base;
    ok(js::get_typedarray_info(e, v, &ty, &n, &base, nullptr, nullptr));
    if (ty != (sizeof(T) == 1 ? napi_uint8_array : napi_float32_array) ||
        (!base && n))
      throw std::runtime_error("Invalid image data");
    p = static_cast<T *>(base);
  }
};
using F32 = Data<float>;
using Bytes = Data<unsigned char>;
inline V floats(E e, const float *source, size_t count) {
  void *target;
  V b, v;
  ok(js::create_arraybuffer(e, count * sizeof(float), &target, &b));
  if (count)
    std::memcpy(target, source, count * sizeof(float));
  ok(js::create_typedarray(e, napi_float32_array, count, b, 0, &v));
  return v;
}
using Args = const V *;
template <size_t N, V (*function)(E, Args)>
V invoke(E e, napi_callback_info info) {
  try {
    size_t n = N;
    V args[N];
    ok(js::get_cb_info(e, info, &n, args, nullptr, nullptr));
    if (n != N)
      throw std::runtime_error("Missing arguments");
    return function(e, args);
  } catch (const std::exception &ex) {
    js::throw_error(e, nullptr, ex.what());
    return nullptr;
  }
}
template <size_t N, V (*fn)(E, Args)>
void expose(E e, V exports, const char *key) {
  V v;
  ok(js::create_function(e, key, NAPI_AUTO_LENGTH, invoke<N, fn>, nullptr, &v));
  put(e, exports, key, v);
}
