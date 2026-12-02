// Input of test/Service/listing.test (fixed layout: the test checks addresses).
// A JNI library without jni.h: an exported Java_* function and functions
// registered with RegisterNatives (a JNINativeMethod table).
typedef void *JNIEnv, *jobject, *jbyteArray, *jstring;
typedef int jint;
typedef long jlong;

// Declared static native in Native.java: (env, jclass, byte[], int).
jint Java_kw_jni_Native_checksum(JNIEnv *env, jobject clazz, jbyteArray data, jint seed) {
  return seed * 31 + (int)(long)data;
}

// Registered at run time (not exported).
static jstring greetImpl(JNIEnv *env, jobject thiz, jstring who, jlong times) {
  return (jstring)((char *)who + times);
}
static float scaleImpl(JNIEnv *env, jobject thiz, float x, double y) {
  return x * (float)y;
}
typedef struct { const char *name, *signature; void *fnPtr; } JNINativeMethod;
const JNINativeMethod kMethods[] = {
    {"greet", "(Ljava/lang/String;J)Ljava/lang/String;", (void *)greetImpl},
    {"scale", "(FD)F", (void *)scaleImpl},
};
