// Native methods for the JNI test (implemented in native.c).
package kw.jni;

public class Native {
  public static native int checksum(byte[] data, int seed);
  public native String greet(String who, long times);
  public native float scale(float x, double y);
  public static native int length(String s);
}
