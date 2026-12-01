//! C99 backend for coffee-ten: prints a loop IR kernel as one C function.

use coffee_ten_loop::{
    Access, AffineExpr, BinaryOp, Buffer, Expr, Guard, Kernel, LoopIrError, LoopNest, UnaryOp,
};
use std::collections::BTreeMap;
use std::fmt;

mod compile;
pub use compile::{
    BENCH_FLAGS, CompileError, CompiledKernel, RunError, TEST_FLAGS, compile, compile_with_flags,
};

/// Why `emit_c` refused a kernel.
#[derive(Clone, Debug, PartialEq)]
pub enum CodegenError {
    /// `Kernel::validate` failed.
    Invalid(LoopIrError),
    /// A kernel, buffer or loop name is not a C identifier.
    BadIdentifier(String),
    /// Two buffers have the same name.
    DuplicateBuffer(String),
    /// A constant is NaN or infinite.
    NonFiniteConst(f32),
    /// A name clashes with C, a helper, math.h when included, or a buffer shadowed by a loop.
    NameClash(String),
    /// A buffer has more elements than a C `long` index can address.
    BufferTooLarge(String),
    /// A raw affine product or prefix sum may overflow a C `long`.
    AffineOverflow(String),
    /// A loop extent exceeds the C `long` counter's representable range.
    LoopTooLarge {
        nest: usize,
        loop_name: String,
        extent: usize,
    },
}

impl fmt::Display for CodegenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(e) => write!(f, "invalid kernel: {e}"),
            Self::BadIdentifier(name) => write!(f, "{name:?} is not a C identifier"),
            Self::DuplicateBuffer(name) => write!(f, "buffer {name} is declared twice"),
            Self::NonFiniteConst(value) => write!(f, "constant {value} is not finite"),
            Self::NameClash(name) => write!(f, "name {name} clashes with C or another name"),
            Self::BufferTooLarge(name) => write!(f, "buffer {name} is too large to index"),
            Self::AffineOverflow(expr) => {
                write!(f, "affine expression may overflow a C long: {expr}")
            }
            Self::LoopTooLarge {
                nest,
                loop_name,
                extent,
            } => write!(
                f,
                "nest {nest}: loop {loop_name} extent {extent} exceeds the C long limit"
            ),
        }
    }
}

impl std::error::Error for CodegenError {}

const MATH_INCLUDE: &str = "#include <math.h>\n\n";
const RELU_HELPER: &str =
    "static inline float ct_relu(float x) { return x > 0.0f ? x : 0.0f; }\n\n";
const MAX_HELPER: &str =
    "static inline float ct_max(float a, float b) { return a > b ? a : b; }\n\n";

/// Names a kernel, buffer or loop must not take: C99 keywords/operators/predefines, helpers and `expf`.
const RESERVED: [&str; 50] = [
    "auto",
    "break",
    "case",
    "char",
    "const",
    "continue",
    "default",
    "do",
    "double",
    "else",
    "enum",
    "extern",
    "float",
    "for",
    "goto",
    "if",
    "inline",
    "int",
    "long",
    "register",
    "restrict",
    "return",
    "short",
    "signed",
    "sizeof",
    "static",
    "struct",
    "switch",
    "typedef",
    "union",
    "unsigned",
    "void",
    "volatile",
    "while",
    "_Bool",
    "_Complex",
    "_Imaginary",
    "_Pragma",
    // C99 predefined macros and the predefined function-name identifier.
    "__LINE__",
    "__FILE__",
    "__DATE__",
    "__TIME__",
    "__STDC__",
    "__STDC_HOSTED__",
    "__STDC_VERSION__",
    "__func__",
    "ct_relu",
    "ct_max",
    "ct_entry",
    "expf",
];

// These object-like C99 math.h macros expand even in a parameter or loop declaration.
const MATH_MACROS: &[&str] = &[
    "HUGE_VAL",
    "HUGE_VALF",
    "HUGE_VALL",
    "INFINITY",
    "NAN",
    "FP_INFINITE",
    "FP_NAN",
    "FP_NORMAL",
    "FP_SUBNORMAL",
    "FP_ZERO",
    "FP_ILOGB0",
    "FP_ILOGBNAN",
    "MATH_ERRNO",
    "MATH_ERREXCEPT",
    "math_errhandling",
];

// Unlike parameters and local variables, a file-scope kernel function cannot shadow
// math.h's typedefs, function declarations or function-like macros. Each function also
// has the C99 float and long-double variants, with suffix f and l respectively.
const MATH_FUNCTIONS: &[&str] = &[
    "acos",
    "asin",
    "atan",
    "atan2",
    "cos",
    "sin",
    "tan",
    "acosh",
    "asinh",
    "atanh",
    "cosh",
    "sinh",
    "tanh",
    "exp",
    "exp2",
    "expm1",
    "frexp",
    "ilogb",
    "ldexp",
    "log",
    "log10",
    "log1p",
    "log2",
    "logb",
    "modf",
    "scalbn",
    "scalbln",
    "cbrt",
    "fabs",
    "hypot",
    "pow",
    "sqrt",
    "erf",
    "erfc",
    "lgamma",
    "tgamma",
    "ceil",
    "floor",
    "nearbyint",
    "rint",
    "lrint",
    "llrint",
    "round",
    "lround",
    "llround",
    "trunc",
    "fmod",
    "remainder",
    "remquo",
    "copysign",
    "nan",
    "nextafter",
    "nexttoward",
    "fdim",
    "fmax",
    "fmin",
    "fma",
];

const MATH_KERNEL_NAMES: &[&str] = &[
    "float_t",
    "double_t",
    "fpclassify",
    "signbit",
    "isfinite",
    "isinf",
    "isnan",
    "isnormal",
    "isgreater",
    "isgreaterequal",
    "isless",
    "islessequal",
    "islessgreater",
    "isunordered",
];

/// Emits `kernel` as one C99 function. Buffers that are stored to are `restrict` outputs;
/// `restrict` is on outputs only, inputs are `const` and may alias each other.
///
/// A buffer of rank >= 2 is a pointer to its rows, `float (*restrict Y)[d1]...[d(r-1)]`,
/// and is indexed per dimension, `Y[e0][e1]...`, not as one flat offset `Y[e0 * d1 + e1]`.
/// Reason: for the flat form InstCombine rewrites the index of a tiled loop into nested
/// `or disjoint` of two variables, which BasicAA in LLVM 18, 19 and 20 cannot decompose,
/// so it cannot prove two rows of a matrix disjoint. Measured by hand on the register-tile
/// matmul (PR #42): clang 18.1.6, 19.1.7 and 20.1.2 keep the 4x16 tile of C in memory (no
/// `phi <16 x float>` in the optimized IR), Apple clang 21 and LLVM 22 keep it in registers.
/// The same kernel with row pointers gets 4 `phi <16 x float>` on all five versions.
/// Rank 0 and 1 stay `float *`.
///
/// Affine products and sums must fit a C `long` at every intermediate operation.
/// This conservative interval check accounts for preceding single-variable guards;
/// a final in-bounds affine result alone does not prove that its C evaluation is safe.
pub fn emit_c(kernel: &Kernel) -> Result<String, CodegenError> {
    kernel.validate().map_err(CodegenError::Invalid)?;
    check_name(&kernel.name)?;
    for (pos, buffer) in kernel.buffers.iter().enumerate() {
        check_name(&buffer.name)?;
        if kernel.buffers[..pos].iter().any(|b| b.name == buffer.name) {
            return Err(CodegenError::DuplicateBuffer(buffer.name.clone()));
        }
        let elements = buffer
            .shape
            .iter()
            .try_fold(1usize, |acc, &n| acc.checked_mul(n))
            .and_then(|n| i64::try_from(n).ok());
        if elements.is_none() {
            return Err(CodegenError::BufferTooLarge(buffer.name.clone()));
        }
    }
    let mut used = Helpers::default();
    for (nest_no, nest) in kernel.nests.iter().enumerate() {
        for l in &nest.loops {
            check_name(&l.name)?;
            // Even an unused loop counter must stop before its increment overflows.
            if i64::try_from(l.extent).is_err() {
                return Err(CodegenError::LoopTooLarge {
                    nest: nest_no,
                    loop_name: l.name.clone(),
                    extent: l.extent,
                });
            }
            // A loop variable with a buffer's name would shadow the parameter.
            if kernel.buffers.iter().any(|b| b.name == l.name) {
                return Err(CodegenError::NameClash(l.name.clone()));
            }
        }
        scan_expr(&nest.body.value, &mut used)?;
    }
    if used.exp {
        check_math_names(kernel)?;
    }

    for nest in &kernel.nests {
        check_affine_arithmetic(nest)?;
    }

    let params: Vec<String> = kernel
        .buffers
        .iter()
        .enumerate()
        .map(|(id, buffer)| {
            let is_output = kernel.nests.iter().any(|n| n.body.target.buffer == id);
            let (constness, restrict) = if is_output {
                ("", "restrict ")
            } else {
                ("const ", "")
            };
            // Rank >= 2: a pointer to rows, `float (*Y)[d1][d2]`; else a plain `float *Y`.
            let rows: String = buffer
                .shape
                .iter()
                .skip(1)
                .map(|d| format!("[{d}]"))
                .collect();
            let name = &buffer.name;
            if rows.is_empty() {
                format!("{constness}float *{restrict}{name}")
            } else {
                format!("{constness}float (*{restrict}{name}){rows}")
            }
        })
        .collect();
    let params = if params.is_empty() {
        "void".to_string()
    } else {
        params.join(", ")
    };

    let mut out = String::new();
    if used.exp {
        out.push_str(MATH_INCLUDE);
    }
    if used.relu {
        out.push_str(RELU_HELPER);
    }
    if used.max {
        out.push_str(MAX_HELPER);
    }
    out.push_str(&format!("void {}({params}) {{\n", kernel.name));
    let temp_prefix = temp_prefix(kernel);
    for nest in &kernel.nests {
        nest_c(&mut out, &kernel.buffers, nest, &temp_prefix);
    }
    out.push_str("}\n");
    Ok(out)
}

#[derive(Default)]
struct Helpers {
    relu: bool,
    max: bool,
    /// The kernel calls `expf`, which needs `<math.h>`.
    exp: bool,
}

/// Rejects non-finite constants and records which helper functions the expression calls.
fn scan_expr(e: &Expr, used: &mut Helpers) -> Result<(), CodegenError> {
    match e {
        Expr::Load(_) => Ok(()),
        Expr::Const(value) => {
            if value.is_finite() {
                Ok(())
            } else {
                Err(CodegenError::NonFiniteConst(*value))
            }
        }
        Expr::Unary(op, x) => {
            used.relu |= *op == UnaryOp::Relu;
            used.exp |= *op == UnaryOp::Exp;
            scan_expr(x, used)
        }
        Expr::Binary(op, a, b) => {
            used.max |= *op == BinaryOp::Max;
            scan_expr(a, used)?;
            scan_expr(b, used)
        }
    }
}

fn check_name(name: &str) -> Result<(), CodegenError> {
    let mut chars = name.chars();
    let starts_ok = matches!(chars.next(), Some(c) if c == '_' || c.is_ascii_alphabetic());
    if !(starts_ok && chars.all(|c| c == '_' || c.is_ascii_alphanumeric())) {
        return Err(CodegenError::BadIdentifier(name.to_string()));
    }
    if RESERVED.contains(&name) {
        return Err(CodegenError::NameClash(name.to_string()));
    }
    Ok(())
}

/// Only Exp includes math.h. Preserve names that work without that header, and local
/// names that merely shadow one of its function declarations or typedefs.
fn check_math_names(kernel: &Kernel) -> Result<(), CodegenError> {
    let name = kernel.name.as_str();
    if MATH_KERNEL_NAMES.contains(&name)
        || MATH_FUNCTIONS.iter().any(|&function| {
            name == function
                || name.strip_suffix('f') == Some(function)
                || name.strip_suffix('l') == Some(function)
        })
    {
        return Err(CodegenError::NameClash(name.to_string()));
    }
    let names = std::iter::once(name)
        .chain(kernel.buffers.iter().map(|b| b.name.as_str()))
        .chain(
            kernel
                .nests
                .iter()
                .flat_map(|n| n.loops.iter().map(|l| l.name.as_str())),
        );
    for name in names {
        if MATH_MACROS.contains(&name) {
            return Err(CodegenError::NameClash(name.to_string()));
        }
    }
    Ok(())
}

// Inclusive loop-value ranges at the current point of evaluation. A guard may only
// tighten ranges after its own arithmetic has been checked.
type AffineRanges<'a> = BTreeMap<&'a str, (i128, i128)>;

fn check_affine_arithmetic(nest: &LoopNest) -> Result<(), CodegenError> {
    let mut ranges: AffineRanges<'_> = nest
        .loops
        .iter()
        .map(|l| (l.name.as_str(), (0, (l.extent - 1) as i128)))
        .collect();
    for guard in &nest.guards {
        check_affine(&guard.expr, &ranges)?;
        narrow_affine_ranges(guard, &mut ranges);
    }
    check_access_arithmetic(&nest.body.target, &ranges)?;
    check_expr_arithmetic(&nest.body.value, &ranges)
}

fn check_access_arithmetic(access: &Access, ranges: &AffineRanges<'_>) -> Result<(), CodegenError> {
    for index in &access.index {
        check_affine(index, ranges)?;
    }
    Ok(())
}

fn check_expr_arithmetic(expr: &Expr, ranges: &AffineRanges<'_>) -> Result<(), CodegenError> {
    match expr {
        Expr::Load(access) => check_access_arithmetic(access, ranges),
        Expr::Const(_) => Ok(()),
        Expr::Unary(_, x) => check_expr_arithmetic(x, ranges),
        Expr::Binary(_, a, b) => {
            check_expr_arithmetic(a, ranges)?;
            check_expr_arithmetic(b, ranges)
        }
    }
}

/// Follow affine_long_c's actual C evaluation order: products first, then the
/// left-associative term sums, then the constant. Bounds are conservative when
/// a variable is repeated; cancellation cannot hide an unsafe raw intermediate.
fn check_affine(expr: &AffineExpr, ranges: &AffineRanges<'_>) -> Result<(), CodegenError> {
    let error = || CodegenError::AffineOverflow(expr.to_string());
    let fits = |(lo, hi): (i128, i128)| {
        if lo < i128::from(i64::MIN) || hi > i128::from(i64::MAX) {
            Err(error())
        } else {
            Ok(())
        }
    };
    let mut prefix = (0i128, 0i128);
    let mut first = true;
    for (name, coeff) in &expr.terms {
        if *coeff == 0 {
            continue;
        }
        let (lo, hi) = ranges[name.as_str()];
        let coefficient = i128::from(*coeff);
        // A leading minus is applied before multiplication. The signed MIN
        // helper is also negative before multiplication, wherever it occurs.
        // Every other negative term computes a positive product, then subtracts.
        let signed_product = *coeff >= 0 || first || *coeff == i64::MIN;
        let multiplier = if signed_product {
            coefficient
        } else {
            -coefficient
        };
        let a = multiplier.checked_mul(lo).ok_or_else(error)?;
        let b = multiplier.checked_mul(hi).ok_or_else(error)?;
        let product = (a.min(b), a.max(b));
        fits(product)?;
        let term = if signed_product {
            product
        } else {
            (-product.1, -product.0)
        };
        prefix = (
            prefix.0.checked_add(term.0).ok_or_else(error)?,
            prefix.1.checked_add(term.1).ok_or_else(error)?,
        );
        fits(prefix)?;
        first = false;
    }
    prefix = (
        prefix
            .0
            .checked_add(i128::from(expr.constant))
            .ok_or_else(error)?,
        prefix
            .1
            .checked_add(i128::from(expr.constant))
            .ok_or_else(error)?,
    );
    fits(prefix)
}

/// Optional tightening for a guard with just one variable after merging terms.
/// Unsupported or overflowing simplifications leave the old, safe overestimate.
fn narrow_affine_ranges(guard: &Guard, ranges: &mut AffineRanges<'_>) {
    let mut merged = BTreeMap::<&str, i128>::new();
    for (name, coeff) in &guard.expr.terms {
        let sum = merged.entry(name.as_str()).or_default();
        let Some(next) = sum.checked_add(i128::from(*coeff)) else {
            return;
        };
        *sum = next;
    }
    merged.retain(|_, c| *c != 0);
    if merged.len() != 1 {
        return;
    }
    let (name, coeff) = merged.into_iter().next().expect("one nonzero term");
    // All inputs are i64, so this subtraction fits i128.
    let slack = i128::from(guard.bound) - 1 - i128::from(guard.expr.constant);
    let (lo, hi) = ranges.get_mut(name).expect("validated loop");
    if coeff > 0 {
        let upper = slack.div_euclid(coeff);
        if upper >= *lo {
            *hi = (*hi).min(upper);
        }
    } else if let Some(magnitude) = coeff.checked_neg() {
        // -m*x <= slack => x >= ceil(-slack/m).
        let numerator = -slack;
        let lower =
            numerator.div_euclid(magnitude) + i128::from(numerator.rem_euclid(magnitude) != 0);
        if lower <= *hi {
            *lo = (*lo).max(lower);
        }
    }
}

fn indent(level: usize) -> String {
    "    ".repeat(level)
}

/// The longest loop (iterations) that clang fully unrolls before its loop vectorizer sees it,
/// at `-O2` on AArch64: a `#pragma clang loop vectorize(enable)` on such a loop gets no
/// vectorization remark, and with `-fno-slp-vectorize` the unrolled code stays scalar.
/// By hand on Apple M5, `-O2 -ffp-contract=fast -fno-vectorize -fno-slp-vectorize`, N = 256
/// matmul, `split(1, j, jo, ji, JI); reorder(1, i, jo, k, ji); vectorize(1, ji)`: JI = 8 / 16
/// is 8 / 16 scalar `fmadd` at 19.3 / 29.4 GFLOP/s with `vectorize(enable)` alone, and 2 / 4
/// `fmla.4s` at 23.4 / 39.1 with `vectorize_width(JI) unroll(disable)`. On x86 clang 18
/// vectorizes a loop of 16 anyway, and the hint is harmless there.
const CLANG_EARLY_UNROLL_LIMIT: usize = 16;

fn nest_c(out: &mut String, buffers: &[Buffer], nest: &LoopNest, temp_prefix: &str) {
    for (depth, l) in nest.loops.iter().enumerate() {
        // A vectorized loop is unrolled by vectorizing it at a width equal to its extent (a
        // power of two, see `apply`), so the whole loop is one vector iteration. `unroll(full)`
        // on it would let clang unroll it completely before the loop vectorizer runs, and with
        // `-fno-slp-vectorize` that leaves scalar code (by hand, N = 256 register tile: 19
        // GFLOP/s, against 121 vectorized); `unroll(disable)` keeps the early unroll away.
        // The same hint goes on a vectorized loop that is not unrolled but is a power of two
        // of at most `CLANG_EARLY_UNROLL_LIMIT`: clang would unroll it the same way. Longer
        // loops keep the plain hint: there `unroll(disable)` would also stop clang from
        // interleaving (N = 256 tiled + vectorize, ji of 64: 58 against 27 GFLOP/s).
        let early_unrolled = l.extent <= CLANG_EARLY_UNROLL_LIMIT && l.extent.is_power_of_two();
        let hints = match (l.vectorize, l.unroll) {
            (false, false) => None,
            (true, false) if !early_unrolled => Some("vectorize(enable)".to_string()),
            (false, true) => Some("unroll(full)".to_string()),
            (true, _) => Some(format!(
                "vectorize(enable) vectorize_width({}) unroll(disable)",
                l.extent
            )),
        };
        if let Some(hints) = hints {
            out.push_str(&format!(
                "{}#pragma clang loop {hints}\n",
                indent(depth + 1)
            ));
        }
        out.push_str(&format!(
            "{}for (long {name} = 0; {name} < {extent}; {name}++) {{\n",
            indent(depth + 1),
            name = l.name,
            extent = l.extent,
        ));
    }
    let mut depth = nest.loops.len();
    for guard in &nest.guards {
        depth += 1;
        out.push_str(&format!(
            "{}if ({} < {}) {{\n",
            indent(depth),
            affine_long_c(&guard.expr),
            long_literal_c(guard.bound)
        ));
    }
    let target = access_c(buffers, &nest.body.target);
    let mut value = expr_c(buffers, &nest.body.value);
    if paren_depth(&value) > MAX_PAREN_DEPTH {
        // Only here does the text differ from the one-expression form: every kernel whose
        // value nests at most `MAX_PAREN_DEPTH` parentheses is printed exactly as before.
        let mut temps = Vec::new();
        value = hoisted_c(buffers, &nest.body.value, temp_prefix, &mut temps).0;
        for (n, temp) in temps.iter().enumerate() {
            out.push_str(&format!(
                "{}float {temp_prefix}{n} = {temp};\n",
                indent(depth + 1)
            ));
        }
    }
    out.push_str(&format!("{}{target} = {value};\n", indent(depth + 1)));
    for depth in (0..depth).rev() {
        out.push_str(&format!("{}}}\n", indent(depth + 1)));
    }
}

/// The minimum i64 is not a signed C decimal literal: its positive magnitude is
/// outside `long`. Build it from representable signed operands instead.
fn long_literal_c(value: i64) -> String {
    if value == i64::MIN {
        "(-9223372036854775807L - 1L)".to_string()
    } else {
        format!("{value}L")
    }
}

/// Preserve the ordinary IR spelling, but keep MIN constants and coefficients signed.
fn affine_long_c(expr: &AffineExpr) -> String {
    if expr.constant != i64::MIN && expr.terms.iter().all(|(_, c)| *c != i64::MIN) {
        return expr.to_string();
    }
    let mut out = String::new();
    let mut append = |value: i64, name: Option<&str>| {
        if value == 0 {
            return;
        }
        let (negative, magnitude) = if value == i64::MIN {
            (false, long_literal_c(value))
        } else {
            (value < 0, value.unsigned_abs().to_string())
        };
        let body = match name {
            Some(name) if value.unsigned_abs() == 1 => name.to_string(),
            Some(name) => format!("{magnitude}*{name}"),
            None => magnitude,
        };
        if out.is_empty() {
            if negative {
                out.push('-');
            }
        } else {
            out.push_str(if negative { " - " } else { " + " });
        }
        out.push_str(&body);
    };
    for (name, coeff) in &expr.terms {
        append(*coeff, Some(name));
    }
    append(expr.constant, None);
    out
}

/// `name[e0][e1]...`, one index per dimension; rank 0 prints `name[0]`.
///
/// Each index is in bounds of its own dimension: `Kernel::validate` (`validate_access`)
/// checks `0 <= e_d <= size_d - 1` per dimension, not only the flat offset, and `emit_c`
/// has run it. So indexing a row pointer per dimension reads the same elements as the flat
/// row-major offset would.
fn access_c(buffers: &[Buffer], access: &Access) -> String {
    let buffer = buffers
        .get(access.buffer)
        .expect("invariant: validate() checked buffer indices");
    if access.index.is_empty() {
        return format!("{}[0]", buffer.name);
    }
    let indices: String = access
        .index
        .iter()
        .map(|e| format!("[{}]", affine_long_c(e)))
        .collect();
    format!("{}{indices}", buffer.name)
}

fn expr_c(buffers: &[Buffer], e: &Expr) -> String {
    match e {
        Expr::Load(access) => access_c(buffers, access),
        Expr::Const(value) => format!("{value:?}f"),
        Expr::Unary(UnaryOp::Neg, x) => format!("-({})", expr_c(buffers, x)),
        Expr::Unary(UnaryOp::Relu, x) => format!("ct_relu({})", expr_c(buffers, x)),
        Expr::Unary(UnaryOp::Exp, x) => format!("expf({})", expr_c(buffers, x)),
        Expr::Binary(BinaryOp::Max, a, b) => {
            format!("ct_max({}, {})", expr_c(buffers, a), expr_c(buffers, b))
        }
        Expr::Binary(BinaryOp::Add, a, b) => infix_c(buffers, "+", a, b),
        Expr::Binary(BinaryOp::Sub, a, b) => infix_c(buffers, "-", a, b),
        Expr::Binary(BinaryOp::Mul, a, b) => infix_c(buffers, "*", a, b),
        Expr::Binary(BinaryOp::Div, a, b) => infix_c(buffers, "/", a, b),
    }
}

fn infix_c(buffers: &[Buffer], op: &str, a: &Expr, b: &Expr) -> String {
    format!("{} {op} {}", operand_c(buffers, a), operand_c(buffers, b))
}

/// An infix operand is parenthesized if it is itself an infix Add, Sub, Mul or Div.
fn operand_c(buffers: &[Buffer], e: &Expr) -> String {
    let text = expr_c(buffers, e);
    if is_infix(e) {
        format!("({text})")
    } else {
        text
    }
}

/// clang refuses parentheses nested deeper than 256 (`-fbracket-depth`, a compiler flag and
/// so part of the protocol, left at its default). A value nested deeper than this is split
/// into `float` temporaries, each nested at most this deep; 56 levels are left for the
/// parentheses of the affine indices.
const MAX_PAREN_DEPTH: usize = 200;

/// The deepest nesting of `(` in `text`.
fn paren_depth(text: &str) -> usize {
    let (mut depth, mut max) = (0usize, 0usize);
    for c in text.bytes() {
        match c {
            b'(' => {
                depth += 1;
                max = max.max(depth);
            }
            b')' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    max
}

/// A prefix that no kernel, buffer or loop name starts with: temporaries are `{prefix}0`,
/// `{prefix}1`, ... `ct_t` unless a name starts with it, then `ct_t_`, `ct_t__`, ...
fn temp_prefix(kernel: &Kernel) -> String {
    let names: Vec<&str> = std::iter::once(kernel.name.as_str())
        .chain(kernel.buffers.iter().map(|b| b.name.as_str()))
        .chain(
            kernel
                .nests
                .iter()
                .flat_map(|n| n.loops.iter().map(|l| l.name.as_str())),
        )
        .collect();
    let mut prefix = "ct_t".to_string();
    while names.iter().any(|name| name.starts_with(&prefix)) {
        prefix.push('_');
    }
    prefix
}

/// `expr_c` with the same tree, operands and operation order, but every subexpression that
/// would push the nesting past `MAX_PAREN_DEPTH` is moved into a temporary: its text goes to
/// `temps` (temporary `n` is `temps[n]`, after every temporary it uses) and its name takes its
/// place. All values are C `float` and evaluated as `float` (`FLT_EVAL_METHOD` 0 on x86-64
/// and AArch64), so storing one in a `float` changes no bit; the operations are pure, so
/// computing a subexpression one statement earlier does not either.
/// Returns the text and its parenthesis depth.
fn hoisted_c(
    buffers: &[Buffer],
    e: &Expr,
    prefix: &str,
    temps: &mut Vec<String>,
) -> (String, usize) {
    match e {
        Expr::Load(access) => {
            let text = access_c(buffers, access);
            let depth = paren_depth(&text);
            (text, depth)
        }
        Expr::Const(_) => (expr_c(buffers, e), 0),
        Expr::Unary(op, x) => {
            let (x, depth) = hoisted_c(buffers, x, prefix, temps);
            let (x, depth) = fit_one_more(x, depth, prefix, temps);
            let text = match op {
                UnaryOp::Neg => format!("-({x})"),
                UnaryOp::Relu => format!("ct_relu({x})"),
                UnaryOp::Exp => format!("expf({x})"),
            };
            (text, depth + 1)
        }
        Expr::Binary(BinaryOp::Max, a, b) => {
            let (a, da) = hoisted_c(buffers, a, prefix, temps);
            let (a, da) = fit_one_more(a, da, prefix, temps);
            let (b, db) = hoisted_c(buffers, b, prefix, temps);
            let (b, db) = fit_one_more(b, db, prefix, temps);
            (format!("ct_max({a}, {b})"), da.max(db) + 1)
        }
        Expr::Binary(op, a, b) => {
            let op = match op {
                BinaryOp::Add => "+",
                BinaryOp::Sub => "-",
                BinaryOp::Mul => "*",
                BinaryOp::Div => "/",
                BinaryOp::Max => unreachable!("handled above"),
            };
            let (a, da) = hoisted_operand_c(buffers, a, prefix, temps);
            let (b, db) = hoisted_operand_c(buffers, b, prefix, temps);
            (format!("{a} {op} {b}"), da.max(db))
        }
    }
}

/// `operand_c` for `hoisted_c`: an infix operand is parenthesized unless it was hoisted.
fn hoisted_operand_c(
    buffers: &[Buffer],
    e: &Expr,
    prefix: &str,
    temps: &mut Vec<String>,
) -> (String, usize) {
    let (text, depth) = hoisted_c(buffers, e, prefix, temps);
    if !is_infix(e) {
        (text, depth)
    } else if depth < MAX_PAREN_DEPTH {
        (format!("({text})"), depth + 1)
    } else {
        (hoist(text, prefix, temps), 0)
    }
}

/// `text` as is if one more parenthesis level around it fits, else hoisted.
fn fit_one_more(
    text: String,
    depth: usize,
    prefix: &str,
    temps: &mut Vec<String>,
) -> (String, usize) {
    if depth < MAX_PAREN_DEPTH {
        (text, depth)
    } else {
        (hoist(text, prefix, temps), 0)
    }
}

/// Moves `text` into the next temporary and returns its name.
fn hoist(text: String, prefix: &str, temps: &mut Vec<String>) -> String {
    temps.push(text);
    format!("{prefix}{}", temps.len() - 1)
}

fn is_infix(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Binary(
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div,
            _,
            _
        )
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use coffee_ten_loop::{AffineExpr, Guard, Loop, Schedule, Store, apply};
    use std::process::Command;

    fn lp(name: &str, extent: usize) -> Loop {
        Loop {
            name: name.to_string(),
            extent,
            vectorize: false,
            unroll: false,
        }
    }

    fn buf(name: &str, shape: &[usize]) -> Buffer {
        Buffer {
            name: name.to_string(),
            shape: shape.to_vec(),
        }
    }

    fn var(name: &str) -> AffineExpr {
        AffineExpr {
            constant: 0,
            terms: vec![(name.to_string(), 1)],
        }
    }

    fn cst(constant: i64) -> AffineExpr {
        AffineExpr {
            constant,
            terms: vec![],
        }
    }

    fn load(buffer: usize, index: Vec<AffineExpr>) -> Expr {
        Expr::Load(Access { buffer, index })
    }

    fn bin(op: BinaryOp, a: Expr, b: Expr) -> Expr {
        Expr::Binary(op, Box::new(a), Box::new(b))
    }

    fn un(op: UnaryOp, x: Expr) -> Expr {
        Expr::Unary(op, Box::new(x))
    }

    fn loop_nest(loops: Vec<Loop>, buffer: usize, index: Vec<AffineExpr>, value: Expr) -> LoopNest {
        LoopNest {
            loops,
            guards: Vec::new(),
            body: Store {
                target: Access { buffer, index },
                value,
            },
        }
    }

    fn kernel(buffers: Vec<Buffer>, nests: Vec<LoopNest>) -> Kernel {
        Kernel {
            name: "k".to_string(),
            buffers,
            nests,
        }
    }

    fn matmul() -> Kernel {
        Kernel {
            name: "matmul".to_string(),
            buffers: vec![buf("A", &[4, 3]), buf("B", &[3, 2]), buf("C", &[4, 2])],
            nests: vec![
                loop_nest(
                    vec![lp("i", 4), lp("j", 2)],
                    2,
                    vec![var("i"), var("j")],
                    Expr::Const(0.0),
                ),
                loop_nest(
                    vec![lp("i", 4), lp("k", 3), lp("j", 2)],
                    2,
                    vec![var("i"), var("j")],
                    bin(
                        BinaryOp::Add,
                        load(2, vec![var("i"), var("j")]),
                        bin(
                            BinaryOp::Mul,
                            load(0, vec![var("i"), var("k")]),
                            load(1, vec![var("k"), var("j")]),
                        ),
                    ),
                ),
            ],
        }
    }

    fn bias_relu() -> Kernel {
        kernel(
            vec![buf("A", &[2, 3]), buf("bias", &[3]), buf("Y", &[2, 3])],
            vec![loop_nest(
                vec![lp("i", 2), lp("j", 3)],
                2,
                vec![var("i"), var("j")],
                un(
                    UnaryOp::Relu,
                    bin(
                        BinaryOp::Add,
                        load(0, vec![var("i"), var("j")]),
                        load(1, vec![var("j")]),
                    ),
                ),
            )],
        )
    }

    /// Compiles `source` with clang as C99 under -Werror; panics if clang is missing or rejects it.
    fn assert_clang_accepts(name: &str, source: &str) {
        let pid = std::process::id();
        let c_path = std::env::temp_dir().join(format!("coffee-ten-{pid}-{name}.c"));
        let o_path = std::env::temp_dir().join(format!("coffee-ten-{pid}-{name}.c.o"));
        std::fs::write(&c_path, source).expect("write C source");
        let output = Command::new("clang")
            .args(["-std=c99", "-Wall", "-Wextra", "-Werror", "-c"])
            .arg(&c_path)
            .arg("-o")
            .arg(&o_path)
            .output()
            .expect("clang must be on PATH");
        let _ = std::fs::remove_file(&o_path);
        std::fs::remove_file(&c_path).expect("remove C source");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "clang rejected {name}:\n{stderr}");
    }

    #[test]
    fn matmul_text_matches_reference() {
        assert_eq!(
            emit_c(&matmul()).unwrap(),
            concat!(
                "void matmul(const float (*A)[3], const float (*B)[2], float (*restrict C)[2]) {\n",
                "    for (long i = 0; i < 4; i++) {\n",
                "        for (long j = 0; j < 2; j++) {\n",
                "            C[i][j] = 0.0f;\n",
                "        }\n",
                "    }\n",
                "    for (long i = 0; i < 4; i++) {\n",
                "        for (long k = 0; k < 3; k++) {\n",
                "            for (long j = 0; j < 2; j++) {\n",
                "                C[i][j] = C[i][j] + (A[i][k] * B[k][j]);\n",
                "            }\n",
                "        }\n",
                "    }\n",
                "}\n",
            )
        );
    }

    /// The matmul with K = 3 split by 2, so the update nest needs a guard.
    fn matmul_split_k() -> Kernel {
        let schedule = Schedule::parse("split(1, k, ko, ki, 2)").unwrap();
        apply(&matmul(), &schedule).unwrap()
    }

    #[test]
    fn guarded_matmul_text_matches_reference() {
        assert_eq!(
            emit_c(&matmul_split_k()).unwrap(),
            concat!(
                "void matmul(const float (*A)[3], const float (*B)[2], float (*restrict C)[2]) {\n",
                "    for (long i = 0; i < 4; i++) {\n",
                "        for (long j = 0; j < 2; j++) {\n",
                "            C[i][j] = 0.0f;\n",
                "        }\n",
                "    }\n",
                "    for (long i = 0; i < 4; i++) {\n",
                "        for (long ko = 0; ko < 2; ko++) {\n",
                "            for (long ki = 0; ki < 2; ki++) {\n",
                "                for (long j = 0; j < 2; j++) {\n",
                "                    if (2*ko + ki < 3L) {\n",
                "                        C[i][j] = C[i][j] + (A[i][2*ko + ki] * B[2*ko + ki][j]);\n",
                "                    }\n",
                "                }\n",
                "            }\n",
                "        }\n",
                "    }\n",
                "}\n",
            )
        );
    }

    #[test]
    fn vectorize_puts_one_pragma_before_the_innermost_for() {
        let schedule = Schedule::parse("vectorize(1, j)").unwrap();
        let text = emit_c(&apply(&matmul(), &schedule).unwrap()).unwrap();
        let mut lines: Vec<&str> = text.lines().collect();
        let pragmas: Vec<usize> = (0..lines.len())
            .filter(|&n| lines[n].contains("#pragma"))
            .collect();
        assert_eq!(pragmas.len(), 1, "{text}");
        let at = pragmas[0];
        // `j` has 2 iterations: a power of two of at most 16, so the width hint.
        assert_eq!(
            lines[at],
            "            #pragma clang loop vectorize(enable) vectorize_width(2) unroll(disable)"
        );
        assert_eq!(lines[at + 1], "            for (long j = 0; j < 2; j++) {");
        // Nest 0 also has a `j` loop; the marked one is the last in the text, in nest 1.
        assert_eq!(
            lines.iter().rposition(|l| l.contains("for (long j")),
            Some(at + 1)
        );
        // Nothing else changes.
        lines.remove(at);
        assert_eq!(lines.join("\n") + "\n", emit_c(&matmul()).unwrap());
    }

    /// Each pragma line of the matmul with `schedule` applied, with the line after it.
    fn pragma_lines(schedule: &str) -> Vec<(String, String)> {
        let schedule = Schedule::parse(schedule).unwrap();
        let text = emit_c(&apply(&matmul(), &schedule).unwrap()).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        (0..lines.len())
            .filter(|&n| lines[n].contains("#pragma"))
            .map(|n| (lines[n].to_string(), lines[n + 1].to_string()))
            .collect()
    }

    #[test]
    fn unroll_puts_one_pragma_before_its_for() {
        assert_eq!(
            pragma_lines("unroll(1, k)"),
            [(
                "        #pragma clang loop unroll(full)".to_string(),
                "        for (long k = 0; k < 3; k++) {".to_string()
            )]
        );
    }

    #[test]
    fn unroll_with_vectorize_is_one_combined_pragma() {
        assert_eq!(
            pragma_lines("vectorize(1, j); unroll(1, j)"),
            [(
                "            #pragma clang loop vectorize(enable) vectorize_width(2) unroll(disable)"
                    .to_string(),
                "            for (long j = 0; j < 2; j++) {".to_string()
            )]
        );
    }

    /// The hint on the vectorized (not unrolled) `ji` of `split(1, j, jo, ji, extent)`.
    fn hint_for_ji(extent: usize) -> String {
        let pragmas = pragma_lines(&format!("split(1, j, jo, ji, {extent}); vectorize(1, ji)"));
        assert_eq!(pragmas.len(), 1, "{pragmas:?}");
        let (pragma, for_line) = &pragmas[0];
        assert_eq!(
            for_line.trim(),
            format!("for (long ji = 0; ji < {extent}; ji++) {{")
        );
        pragma.trim().to_string()
    }

    #[test]
    fn a_vectorized_power_of_two_loop_up_to_16_gets_the_width_hint() {
        for extent in [1, 2, 4, 8, 16] {
            assert_eq!(
                hint_for_ji(extent),
                format!(
                    "#pragma clang loop vectorize(enable) vectorize_width({extent}) unroll(disable)"
                )
            );
        }
    }

    #[test]
    fn other_vectorized_loops_keep_the_plain_hint() {
        // Not a power of two (clang would ignore the width), or longer than 16.
        for extent in [3, 6, 12, 17, 32, 64] {
            assert_eq!(
                hint_for_ji(extent),
                "#pragma clang loop vectorize(enable)",
                "extent {extent}"
            );
        }
    }

    #[test]
    fn two_guards_nest_in_order() {
        let mut k = matmul_split_k();
        k.nests[1].guards.push(Guard {
            expr: var("ki"),
            bound: 2,
        });
        let c = emit_c(&k).unwrap();
        assert!(c.contains(concat!(
            "                    if (2*ko + ki < 3L) {\n",
            "                        if (ki < 2L) {\n",
            "                            C[i][j] = ",
        )));
        assert!(c.contains(concat!(
            "                        }\n",
            "                    }\n",
            "                }\n",
        )));
    }

    #[test]
    fn relu_bias_uses_relu_helper_only() {
        let c = emit_c(&bias_relu()).unwrap();
        assert!(c.contains("static inline float ct_relu"));
        assert!(!c.contains("ct_max"));
        assert!(c.contains("            Y[i][j] = ct_relu(A[i][j] + bias[j]);\n"));
        assert!(c.contains(
            "void k(const float (*A)[3], const float *bias, float (*restrict Y)[3]) {\n"
        ));
    }

    #[test]
    fn max_and_neg_emit_helper_and_calls() {
        let k = kernel(
            vec![buf("A", &[4]), buf("Y", &[4])],
            vec![loop_nest(
                vec![lp("i", 4)],
                1,
                vec![var("i")],
                bin(
                    BinaryOp::Max,
                    load(0, vec![var("i")]),
                    un(UnaryOp::Neg, load(0, vec![var("i")])),
                ),
            )],
        );
        assert_eq!(
            emit_c(&k).unwrap(),
            concat!(
                "static inline float ct_max(float a, float b) { return a > b ? a : b; }\n",
                "\n",
                "void k(const float *A, float *restrict Y) {\n",
                "    for (long i = 0; i < 4; i++) {\n",
                "        Y[i] = ct_max(A[i], -(A[i]));\n",
                "    }\n",
                "}\n",
            )
        );
    }

    /// `Y[i] = exp(A[i]) / B[i]` over 4 elements.
    fn exp_div() -> Kernel {
        kernel(
            vec![buf("A", &[4]), buf("B", &[4]), buf("Y", &[4])],
            vec![loop_nest(
                vec![lp("i", 4)],
                2,
                vec![var("i")],
                bin(
                    BinaryOp::Div,
                    un(UnaryOp::Exp, load(0, vec![var("i")])),
                    load(1, vec![var("i")]),
                ),
            )],
        )
    }

    #[test]
    fn exp_div_text_includes_math_h() {
        assert_eq!(
            emit_c(&exp_div()).unwrap(),
            concat!(
                "#include <math.h>\n",
                "\n",
                "void k(const float *A, const float *B, float *restrict Y) {\n",
                "    for (long i = 0; i < 4; i++) {\n",
                "        Y[i] = expf(A[i]) / B[i];\n",
                "    }\n",
                "}\n",
            )
        );
    }

    #[test]
    fn math_h_only_when_expf_is_used() {
        assert!(!emit_c(&bias_relu()).unwrap().contains("math.h"));
        let k = kernel(
            vec![buf("A", &[4]), buf("Y", &[4])],
            vec![loop_nest(
                vec![lp("i", 4)],
                1,
                vec![var("i")],
                bin(
                    BinaryOp::Div,
                    load(0, vec![var("i")]),
                    bin(BinaryOp::Div, load(0, vec![var("i")]), Expr::Const(2.0)),
                ),
            )],
        );
        let c = emit_c(&k).unwrap();
        // div alone needs no header; the right operand keeps its parentheses
        assert!(!c.contains("math.h"));
        assert!(c.contains("Y[i] = A[i] / (A[i] / 2.0f);\n"), "{c}");
    }

    #[test]
    fn expf_is_a_reserved_name() {
        let mut k = exp_div();
        k.buffers[1].name = "expf".to_string();
        assert_eq!(emit_c(&k), Err(CodegenError::NameClash("expf".to_string())));
    }

    #[test]
    fn math_header_names_are_rejected_only_where_they_collide() {
        for name in ["NAN", "INFINITY", "HUGE_VALF", "FP_NAN", "math_errhandling"] {
            let mut k = exp_div();
            k.buffers[0].name = name.to_string();
            assert_eq!(emit_c(&k), Err(CodegenError::NameClash(name.to_string())));
            k.buffers[0].name = "A".to_string();
            k.nests[0].loops[0].name = name.to_string();
            k.nests[0].body.target.index[0].terms[0].0 = name.to_string();
            // The expression has two loads; use a scalar Exp to keep this case independent.
            k.nests[0].body.value = un(UnaryOp::Exp, Expr::Const(0.0));
            assert_eq!(emit_c(&k), Err(CodegenError::NameClash(name.to_string())));
        }
        for name in ["NAN", "sin", "sqrtf", "fpclassify", "float_t"] {
            let mut k = exp_div();
            k.name = name.to_string();
            assert_eq!(emit_c(&k), Err(CodegenError::NameClash(name.to_string())));
        }
    }

    #[test]
    fn non_exp_math_names_and_local_function_names_still_compile() {
        for name in ["NAN", "INFINITY", "sin", "fpclassify", "float_t"] {
            let mut k = kernel(
                vec![buf(name, &[]), buf("Y", &[])],
                vec![loop_nest(vec![], 1, vec![], load(0, vec![]))],
            );
            let expected = format!(
                "void k(const float *{name}, float *restrict Y) {{\n    Y[0] = {name}[0];\n}}\n"
            );
            assert_eq!(emit_c(&k).unwrap(), expected);
            assert_clang_accepts(&format!("non_exp_{name}"), &expected);
            if !matches!(name, "NAN" | "INFINITY") {
                k.nests[0].body.value = un(UnaryOp::Exp, load(0, vec![]));
                assert_clang_accepts(&format!("exp_local_{name}"), &emit_c(&k).unwrap());
            }
        }
    }

    #[test]
    fn constants_print_as_c_float_literals() {
        assert_eq!(expr_c(&[], &Expr::Const(0.0)), "0.0f");
        assert_eq!(expr_c(&[], &Expr::Const(-0.0)), "-0.0f");
        assert_eq!(expr_c(&[], &Expr::Const(0.5)), "0.5f");
        assert_eq!(expr_c(&[], &Expr::Const(1e-7)), "1e-7f");
    }

    #[test]
    fn rank_zero_buffer_and_empty_nest() {
        let k = kernel(
            vec![buf("s", &[])],
            vec![loop_nest(vec![], 0, vec![], Expr::Const(1.0))],
        );
        assert_eq!(
            emit_c(&k).unwrap(),
            "void k(float *restrict s) {\n    s[0] = 1.0f;\n}\n"
        );
    }

    #[test]
    fn buffer_too_large_for_long_is_rejected() {
        // 2 * 2^31 * 2^31 = 2^63 elements: one more than i64::MAX.
        let k = kernel(
            vec![buf("Y", &[2]), buf("A", &[2, 1 << 31, 1 << 31])],
            vec![loop_nest(
                vec![lp("i", 2)],
                0,
                vec![var("i")],
                load(1, vec![var("i"), cst(0), cst(0)]),
            )],
        );
        assert_eq!(
            emit_c(&k),
            Err(CodegenError::BufferTooLarge("A".to_string()))
        );
        // 2^62 elements still fit.
        let mut k = k;
        k.buffers[1].shape = vec![2, 1 << 31, 1 << 30];
        assert!(emit_c(&k).is_ok());
    }

    #[test]
    fn loop_named_like_a_buffer_is_rejected() {
        let mut k = matmul();
        k.nests[0].loops[0].name = "A".to_string();
        k.nests[0].body.target.index[0] = var("A");
        assert_eq!(emit_c(&k), Err(CodegenError::NameClash("A".to_string())));
    }

    #[test]
    fn pragma_operator_is_rejected_for_every_identifier_role() {
        let original = kernel(
            vec![buf("Y", &[1])],
            vec![loop_nest(
                vec![lp("i", 1)],
                0,
                vec![cst(0)],
                Expr::Const(1.0),
            )],
        );
        for role in ["kernel", "buffer", "loop"] {
            let mut k = original.clone();
            match role {
                "kernel" => k.name = "_Pragma".to_string(),
                "buffer" => k.buffers[0].name = "_Pragma".to_string(),
                "loop" => k.nests[0].loops[0].name = "_Pragma".to_string(),
                _ => unreachable!(),
            }
            assert_eq!(k.validate(), Ok(()));
            assert_eq!(
                emit_c(&k),
                Err(CodegenError::NameClash("_Pragma".to_string())),
                "{role}"
            );
        }
        let mut ordinary = original;
        ordinary.name = "_Pragma_value".to_string();
        assert!(emit_c(&ordinary).is_ok());
    }

    #[test]
    fn predefined_c_names_are_rejected_in_every_identifier_role() {
        let original = kernel(
            vec![buf("Y", &[1])],
            vec![loop_nest(
                vec![lp("i", 1)],
                0,
                vec![cst(0)],
                Expr::Const(1.0),
            )],
        );
        for name in [
            "__LINE__",
            "__FILE__",
            "__DATE__",
            "__TIME__",
            "__STDC__",
            "__STDC_HOSTED__",
            "__STDC_VERSION__",
            "__func__",
        ] {
            for role in ["kernel", "buffer", "loop"] {
                let mut k = original.clone();
                match role {
                    "kernel" => k.name = name.to_string(),
                    "buffer" => k.buffers[0].name = name.to_string(),
                    "loop" => k.nests[0].loops[0].name = name.to_string(),
                    _ => unreachable!(),
                }
                assert_eq!(k.validate(), Ok(()));
                assert_eq!(
                    emit_c(&k),
                    Err(CodegenError::NameClash(name.to_string())),
                    "{name} as {role}"
                );
            }
        }
        for name in ["__LINE___value", "__func___value", "_Pragma_value"] {
            let mut k = original.clone();
            k.name = name.to_string();
            let source = emit_c(&k).unwrap();
            assert_clang_accepts(name, &source);
        }
    }

    #[test]
    fn keyword_and_helper_names_are_rejected() {
        let mut k = bias_relu();
        k.buffers[1].name = "int".to_string();
        assert_eq!(emit_c(&k), Err(CodegenError::NameClash("int".to_string())));
        k.buffers[1].name = "ct_relu".to_string();
        assert_eq!(
            emit_c(&k),
            Err(CodegenError::NameClash("ct_relu".to_string()))
        );
    }

    #[test]
    fn invalid_kernel_is_rejected() {
        let k = kernel(
            vec![buf("Y", &[4])],
            vec![loop_nest(
                vec![lp("i", 0)],
                0,
                vec![var("i")],
                Expr::Const(0.0),
            )],
        );
        assert_eq!(
            emit_c(&k),
            Err(CodegenError::Invalid(LoopIrError::EmptyExtent {
                nest: 0,
                loop_name: "i".to_string()
            }))
        );
    }

    #[test]
    fn bad_kernel_name_is_rejected() {
        let mut k = matmul();
        k.name = "my-kernel".to_string();
        assert_eq!(
            emit_c(&k),
            Err(CodegenError::BadIdentifier("my-kernel".to_string()))
        );
    }

    #[test]
    fn bad_buffer_name_is_rejected() {
        let mut k = bias_relu();
        k.buffers[1].name = "1x".to_string();
        assert_eq!(
            emit_c(&k),
            Err(CodegenError::BadIdentifier("1x".to_string()))
        );
    }

    #[test]
    fn duplicate_buffer_name_is_rejected() {
        let mut k = matmul();
        k.buffers[1].name = "A".to_string();
        assert_eq!(
            emit_c(&k),
            Err(CodegenError::DuplicateBuffer("A".to_string()))
        );
    }

    #[test]
    fn nan_constant_is_rejected() {
        let k = kernel(
            vec![buf("Y", &[1])],
            vec![loop_nest(
                vec![lp("i", 1)],
                0,
                vec![var("i")],
                Expr::Const(f32::NAN),
            )],
        );
        assert!(matches!(
            emit_c(&k),
            Err(CodegenError::NonFiniteConst(value)) if value.is_nan()
        ));
    }

    #[test]
    fn matmul_compiles_with_clang() {
        assert_clang_accepts("matmul", &emit_c(&matmul()).unwrap());
    }

    #[test]
    fn guarded_matmul_compiles_with_clang() {
        assert_clang_accepts("matmul_split_k", &emit_c(&matmul_split_k()).unwrap());
    }

    #[test]
    fn exp_div_compiles_with_clang() {
        assert_clang_accepts("exp_div", &emit_c(&exp_div()).unwrap());
    }

    #[test]
    fn bias_relu_compiles_with_clang() {
        assert_clang_accepts("bias_relu", &emit_c(&bias_relu()).unwrap());
    }

    /// `Y[i] = -(-(... X[i] ...))` with `negs` negations.
    fn neg_chain(negs: usize) -> Kernel {
        let mut value = load(0, vec![var("i")]);
        for _ in 0..negs {
            value = un(UnaryOp::Neg, value);
        }
        kernel(
            vec![buf("X", &[4]), buf("Y", &[4])],
            vec![loop_nest(vec![lp("i", 4)], 1, vec![var("i")], value)],
        )
    }

    fn nested(text: &str, open: &str, n: usize) -> String {
        format!("{}{text}{}", open.repeat(n), ")".repeat(n))
    }

    fn assert_every_line_fits(source: &str) {
        for line in source.lines() {
            assert!(paren_depth(line) <= MAX_PAREN_DEPTH, "too deep: {line}");
        }
    }

    #[test]
    fn a_value_at_the_depth_limit_stays_one_expression() {
        let c = emit_c(&neg_chain(MAX_PAREN_DEPTH)).unwrap();
        assert_eq!(
            c,
            format!(
                "void k(const float *X, float *restrict Y) {{\n    \
                 for (long i = 0; i < 4; i++) {{\n        Y[i] = {};\n    }}\n}}\n",
                nested("X[i]", "-(", MAX_PAREN_DEPTH)
            )
        );
        assert_clang_accepts("neg_chain_200", &c);
    }

    #[test]
    fn one_level_past_the_limit_moves_the_deepest_operand_into_a_temporary() {
        let c = emit_c(&neg_chain(MAX_PAREN_DEPTH + 1)).unwrap();
        assert_eq!(
            c,
            format!(
                "void k(const float *X, float *restrict Y) {{\n    \
                 for (long i = 0; i < 4; i++) {{\n        float ct_t0 = {};\n        \
                 Y[i] = -(ct_t0);\n    }}\n}}\n",
                nested("X[i]", "-(", MAX_PAREN_DEPTH)
            )
        );
        assert_clang_accepts("neg_chain_201", &c);
    }

    #[test]
    fn a_999_level_chain_is_split_every_200_levels_and_compiles() {
        let c = emit_c(&neg_chain(999)).unwrap();
        assert_every_line_fits(&c);
        // 999 = 4 * 200 + 199: four full temporaries, the rest in the store.
        for n in 0..4 {
            assert!(c.contains(&format!("        float ct_t{n} = ")), "{n}");
        }
        assert!(!c.contains("ct_t4"));
        assert!(c.contains(&format!("        Y[i] = {};\n", nested("ct_t3", "-(", 199))));
        assert_clang_accepts("neg_chain_999", &c);
    }

    /// 400 levels of every op but `exp`, with the deep side on the left and on the right.
    fn mixed_chain(levels: usize) -> Kernel {
        let x = || load(0, vec![var("i")]);
        let mut value = x();
        for level in 0..levels {
            value = match level % 7 {
                0 => un(UnaryOp::Neg, value),
                1 => bin(BinaryOp::Add, value, x()),
                2 => bin(BinaryOp::Sub, x(), value),
                3 => bin(BinaryOp::Mul, Expr::Const(0.75), value),
                4 => bin(BinaryOp::Div, value, Expr::Const(1.25)),
                5 => bin(BinaryOp::Max, x(), value),
                _ => un(UnaryOp::Relu, value),
            };
        }
        kernel(
            vec![buf("X", &[4]), buf("Y", &[4])],
            vec![loop_nest(vec![lp("i", 4)], 1, vec![var("i")], value)],
        )
    }

    #[test]
    fn a_deep_mixed_expression_compiles_with_temporaries() {
        let k = mixed_chain(400);
        let flat = expr_c(&k.buffers, &k.nests[0].body.value);
        assert!(
            paren_depth(&flat) > 256,
            "the one-expression form is too deep"
        );
        let c = emit_c(&k).unwrap();
        assert!(c.contains("float ct_t0 = "));
        assert_every_line_fits(&c);
        assert_clang_accepts("mixed_chain_400", &c);
    }

    #[test]
    fn temporaries_take_a_prefix_no_name_starts_with() {
        let mut value = load(0, vec![var("ct_t_")]);
        for _ in 0..450 {
            value = un(UnaryOp::Neg, value);
        }
        let k = kernel(
            vec![buf("ct_t0", &[4]), buf("Y", &[4])],
            vec![loop_nest(
                vec![lp("ct_t_", 4)],
                1,
                vec![var("ct_t_")],
                value,
            )],
        );
        let c = emit_c(&k).unwrap();
        assert!(c.contains("float ct_t__0 = "));
        assert!(c.contains("float ct_t__1 = "));
        assert!(!c.contains("float ct_t0 ") && !c.contains("float ct_t_0 "));
        assert_clang_accepts("prefixed_temps", &c);
    }
}
