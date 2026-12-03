//===- JSOps.td - JavaScript expressions ---------------------*- tablegen -*-===//
//
// `js` holds JavaScript expression trees for analysis and folding (J2 of
// docs/js-design.md). An expression is a func.func without arguments that
// returns one !js.value; its subexpressions that the dialect does not model
// (variables, calls, member accesses, function expressions, ...) are
// `js.leaf` ops that stand for the original syntax and are never evaluated.
// Folding follows ECMAScript exactly for primitive values
// (kraftwerk/JS/Semantics.h); short-circuit operators and the conditional
// drop an operand only where JavaScript itself would not evaluate it.
//
// Constant values are attributes (kraftwerk::jsir::valueAttr): f64 FloatAttr
// = number, StringAttr = string (WTF-8 for lone surrogates), BoolAttr =
// boolean, UnitAttr = null, i8 IntegerAttr 0 = undefined.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_DIALECT_JS_JSOPS_TD
#define KRAFTWERK_DIALECT_JS_JSOPS_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinAttributes.td"
include "mlir/IR/CommonAttrConstraints.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def JS_Dialect : Dialect {
  let name = "js";
  let summary = "JavaScript expressions";
  let cppNamespace = "::kraftwerk::jsir";
  let useDefaultTypePrinterParser = 1;
  let hasConstantMaterializer = 1;
  let extraClassDeclaration = [{
    void registerTypes();
  }];
}

class JS_Op<string mnemonic, list<Trait> traits = []> : Op<JS_Dialect, mnemonic, traits>;

def JS_ValueType : TypeDef<JS_Dialect, "Value"> {
  let mnemonic = "value";
  let summary = "any JavaScript value";
}
def JS_Value : Type<CPred<"::llvm::isa<::kraftwerk::jsir::ValueType>($_self)">,
                    "JavaScript value", "::kraftwerk::jsir::ValueType">,
               BuildableType<"::kraftwerk::jsir::ValueType::get($_builder.getContext())">;

def JS_ConstantOp : JS_Op<"constant", [ConstantLike, Pure]> {
  let summary = "a primitive value";
  let arguments = (ins AnyAttr:$value);
  let results = (outs JS_Value:$result);
  let assemblyFormat = "$value attr-dict";
  let hasFolder = 1;
}

def JS_LeafOp : JS_Op<"leaf"> {
  let summary = "a subexpression the dialect does not model";
  let description = [{
    Stands for syntax kept as it is (`index` into the expression's leaves).
    `kind` says what is known about its value without evaluating it:
    "object" (a fresh array or object literal without side effects: truthy,
    typeof "object"), "function" (a function or class expression: truthy,
    typeof "function"), or "" (nothing). Leaves may have side effects; they
    are never removed by folding except where JavaScript would not
    evaluate them.
  }];
  let arguments = (ins I64Attr:$index, StrAttr:$kind);
  let results = (outs JS_Value:$result);
  let assemblyFormat = "$index $kind attr-dict";
}

def JS_UnaryOp : JS_Op<"unary"> {
  let summary = "- + ! ~ typeof void";
  let arguments = (ins StrAttr:$op, JS_Value:$operand);
  let results = (outs JS_Value:$result);
  let assemblyFormat = "$op $operand attr-dict";
  let hasFolder = 1;
}

def JS_BinaryOp : JS_Op<"binary"> {
  let summary = "a binary operator (not in, instanceof)";
  let arguments = (ins StrAttr:$op, JS_Value:$lhs, JS_Value:$rhs);
  let results = (outs JS_Value:$result);
  let assemblyFormat = "$op $lhs `,` $rhs attr-dict";
  let hasFolder = 1;
}

def JS_LogicalOp : JS_Op<"logical"> {
  let summary = "&& || ?? (the rhs is evaluated only when needed)";
  let arguments = (ins StrAttr:$op, JS_Value:$lhs, JS_Value:$rhs);
  let results = (outs JS_Value:$result);
  let assemblyFormat = "$op $lhs `,` $rhs attr-dict";
  let hasFolder = 1;
}

def JS_ConditionalOp : JS_Op<"conditional"> {
  let summary = "test ? a : b (only the taken arm is evaluated)";
  let arguments = (ins JS_Value:$test, JS_Value:$consequent, JS_Value:$alternate);
  let results = (outs JS_Value:$result);
  let assemblyFormat = "$test `,` $consequent `,` $alternate attr-dict";
  let hasFolder = 1;
}

def JS_ToBoolOp : JS_Op<"to_bool", [Pure]> {
  let summary = "ECMAScript ToBoolean (!js.value -> i1) for cf.cond_br";
  let arguments = (ins JS_Value:$value);
  let results = (outs I1:$result);
  let assemblyFormat = "$value attr-dict";
  let hasFolder = 1;
}

def JS_EnvGetOp : JS_Op<"env_get"> {
  let summary = "read a captured or global variable from the environment";
  let arguments = (ins StrAttr:$name);
  let results = (outs JS_Value:$result);
  let assemblyFormat = "$name attr-dict";
}

def JS_EnvSetOp : JS_Op<"env_set"> {
  let summary = "write a captured or global variable in the environment";
  let arguments = (ins StrAttr:$name, JS_Value:$value);
  let assemblyFormat = "$name `,` $value attr-dict";
}

def JS_GetPropOp : JS_Op<"get_prop"> {
  let summary = "property read object[key]";
  let arguments = (ins JS_Value:$object, JS_Value:$key);
  let results = (outs JS_Value:$result);
  let assemblyFormat = "$object `[` $key `]` attr-dict";
}

def JS_SetPropOp : JS_Op<"set_prop"> {
  let summary = "property write object[key] = value";
  let arguments = (ins JS_Value:$object, JS_Value:$key, JS_Value:$value);
  let assemblyFormat = "$object `[` $key `]` `=` $value attr-dict";
}

def JS_DeletePropOp : JS_Op<"delete_prop"> {
  let summary = "delete object[key]";
  let arguments = (ins JS_Value:$object, JS_Value:$key);
  let results = (outs JS_Value:$result);
  let assemblyFormat = "$object `[` $key `]` attr-dict";
}

def JS_ObjectOp : JS_Op<"object", [Pure]> {
  let summary = "fresh object literal from alternating key/value operands";
  let arguments = (ins Variadic<JS_Value>:$kv);
  let results = (outs JS_Value:$result);
  let assemblyFormat = "`(` $kv `)` attr-dict";
}

def JS_ArrayOp : JS_Op<"array", [Pure]> {
  let summary = "fresh array literal";
  let arguments = (ins Variadic<JS_Value>:$elements);
  let results = (outs JS_Value:$result);
  let assemblyFormat = "`(` $elements `)` attr-dict";
}

def JS_ClosureOp : JS_Op<"closure", [Pure]> {
  let summary = "closure referencing a function";
  let arguments = (ins StrAttr:$name);
  let results = (outs JS_Value:$result);
  let assemblyFormat = "$name attr-dict";
}

def JS_CallOp : JS_Op<"call"> {
  let summary = "function or method call";
  let arguments = (ins JS_Value:$callee, JS_Value:$thisVal, Variadic<JS_Value>:$args);
  let results = (outs JS_Value:$result);
  let assemblyFormat = "$callee `(` $thisVal (`,` $args^)? `)` attr-dict";
}

def JS_NewOp : JS_Op<"new"> {
  let summary = "constructor call new callee(args...)";
  let arguments = (ins JS_Value:$callee, Variadic<JS_Value>:$args);
  let results = (outs JS_Value:$result);
  let assemblyFormat = "$callee `(` $args `)` attr-dict";
}

def JS_ThrowOp : JS_Op<"throw", [Terminator]> {
  let summary = "throw a JavaScript exception";
  let arguments = (ins JS_Value:$value);
  let assemblyFormat = "$value attr-dict";
}

#endif
