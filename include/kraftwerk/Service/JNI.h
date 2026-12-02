//===- JNI.h - JNI entry points of native libraries ------------*- C++ -*-===//
//
// Native libraries of Android apps call into the JVM through JNI: methods
// declared `native` in Java are implemented as exported `Java_<class>_
// <method>` functions or registered at run time with RegisterNatives from
// tables of {name, signature, function} (JNINativeMethod). This file finds
// those entry points, names them, and gives them C prototypes with the JNI
// types (JNIEnv *, jobject, jint, jstring, ...) from their Java signature,
// so lifted code reads like the JNI source.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_SERVICE_JNI_H
#define KRAFTWERK_SERVICE_JNI_H

#include "kraftwerk/Service/Prototypes.h"
#include "kraftwerk/Support/BinaryImage.h"

#include "llvm/ADT/StringRef.h"

#include <optional>
#include <string>
#include <vector>

namespace kraftwerk {
class DexSession;
}

namespace kraftwerk::service {

/// The C prototype of a native method `name` with Java signature `sig`
/// ("(Ljava/lang/String;I)Z"): JNIEnv *env, jobject thiz or jclass clazz
/// (static), then the parameters. Nullopt for a malformed signature.
std::optional<Prototype> jniPrototype(llvm::StringRef name, llvm::StringRef sig,
                                      bool isStatic);

/// JNI's symbol for a native method: "Java_" + mangled class + "_" +
/// mangled method, and with `withArgs` "__" + the mangled parameter types
/// (the form for overloaded methods). `classDesc` is "Lcom/x/Y;".
std::string jniSymbol(llvm::StringRef classDesc, llvm::StringRef method,
                      llvm::StringRef sig, bool withArgs);

/// Extra prototypes (JNI entry points) consulted by PrototypeDB::function
/// before the headers; process-wide.
void registerPrototype(const Prototype &p);

/// The JNIEnv function in table slot `slot` (offset / pointer size):
/// "GetStringUTFChars" with its prototype (from the NDK jni.h).
std::optional<Prototype> jniFunction(unsigned slot);
std::optional<Prototype> extraPrototype(llvm::StringRef name);

/// Finds JNINativeMethod tables (pointer triples: identifier string, JNI
/// signature string, code) in the image's data, names their functions
/// `jni_<method>` (unless they have a symbol) and registers prototypes for
/// them (the receiver typed jobject: static or not is not in the table).
/// Returns the number of functions found.
unsigned addJNIEntryPoints(BinaryImage &image);

/// Registers the prototypes of the DEX's native methods under their
/// `Java_*` symbols (short and long form). Returns the number of methods.
unsigned registerDexNatives(DexSession &dex);

/// Native libraries in an APK: entries "lib/<abi>/<name>.so".
struct ApkLib {
  std::string entry, abi;
  uint64_t size = 0;
};
std::vector<ApkLib> apkNativeLibs(const std::string &apkPath);
/// Extracts `entry` next to the APK (APK.kraftwerk-libs/<entry>) and
/// returns the file's path, or "" with `error`.
std::string extractApkEntry(const std::string &apkPath, const std::string &entry,
                            std::string &error);

} // namespace kraftwerk::service

#endif
