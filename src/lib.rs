//! Rust bindings for HPTT (High-Performance Tensor Transposition)
//!
//! This crate provides safe Rust bindings to the HPTT C++ library for
//! high-performance out-of-place tensor transpositions.
//!
//! # Example
//!
//! ```no_run
//! use hptt::{transpose_f64, MemoryOrder};
//!
//! // Transpose a 3D tensor [2, 3, 4] -> [3, 2, 4]
//! let input = vec![1.0; 2 * 3 * 4];
//! let mut output = vec![0.0; 3 * 2 * 4];
//!
//! transpose_f64(
//!     &[1, 0, 2],           // permutation: swap first two dims
//!     1.0,                  // alpha
//!     &input,
//!     &[2, 3, 4],           // shape
//!     0.0,                  // beta (overwrite)
//!     &mut output,
//!     1,                    // single thread
//!     MemoryOrder::RowMajor,
//! ).expect("transpose failed");
//! ```

mod ffi;

pub use num_complex::{Complex32, Complex64};
use std::os::raw::c_int;

/// Memory layout order for tensor data
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryOrder {
    /// Row-major (C order): rightmost index is stride-1
    RowMajor,
    /// Column-major (Fortran order): leftmost index is stride-1
    ColumnMajor,
}

impl MemoryOrder {
    fn to_hptt_flag(self) -> c_int {
        match self {
            MemoryOrder::RowMajor => 1,
            MemoryOrder::ColumnMajor => 0,
        }
    }
}

/// Error type for HPTT operations
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// Dimension mismatch between permutation and shape
    DimensionMismatch { perm_len: usize, shape_len: usize },
    /// Invalid permutation (not a valid permutation of 0..n-1)
    InvalidPermutation,
    /// Buffer size mismatch
    BufferSizeMismatch { expected: usize, actual: usize },
    /// Value does not fit in C API integer range (c_int / i32)
    ValueOutOfRange { field: &'static str, value: usize },
    /// Tensor element count overflowed usize while multiplying shape dimensions
    ElementCountOverflow,
    /// Outer size length doesn't match shape length
    OuterSizeLengthMismatch { expected: usize, actual: usize },
    /// Outer size is smaller than shape size for a dimension
    OuterSizeTooSmall {
        dim: usize,
        outer_size: usize,
        shape_size: usize,
    },
    /// num_threads must be >= 1; 0 is not accepted
    NumThreadsZero,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::DimensionMismatch {
                perm_len,
                shape_len,
            } => {
                write!(
                    f,
                    "Permutation length ({}) doesn't match shape length ({})",
                    perm_len, shape_len
                )
            }
            Error::InvalidPermutation => write!(f, "Invalid permutation"),
            Error::BufferSizeMismatch { expected, actual } => {
                write!(
                    f,
                    "Buffer size mismatch: expected {}, got {}",
                    expected, actual
                )
            }
            Error::ValueOutOfRange { field, value } => {
                write!(f, "Value out of range for {}: {}", field, value)
            }
            Error::ElementCountOverflow => write!(f, "Tensor element count overflow"),
            Error::OuterSizeLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "Outer size length ({}) doesn't match shape length ({})",
                    actual, expected
                )
            }
            Error::OuterSizeTooSmall {
                dim,
                outer_size,
                shape_size,
            } => {
                write!(
                    f,
                    "Outer size ({}) is smaller than shape size ({}) for dimension {}",
                    outer_size, shape_size, dim
                )
            }
            Error::NumThreadsZero => write!(f, "num_threads must be >= 1"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// Validate permutation and shape compatibility
fn validate_permutation(perm: &[usize], shape: &[usize]) -> Result<()> {
    if perm.len() != shape.len() {
        return Err(Error::DimensionMismatch {
            perm_len: perm.len(),
            shape_len: shape.len(),
        });
    }

    // Check that perm is a valid permutation of 0..n-1
    let mut seen = vec![false; perm.len()];
    for &p in perm {
        if p >= perm.len() {
            return Err(Error::InvalidPermutation);
        }
        if seen[p] {
            return Err(Error::InvalidPermutation);
        }
        seen[p] = true;
    }

    Ok(())
}

/// Calculate total number of elements from shape
fn total_elements(shape: &[usize]) -> Result<usize> {
    // The product of the other extents may overflow before it reaches the 0.
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or(Error::ElementCountOverflow)
}

/// Validate outer_size against shape: each outer_size[i] >= required_size[i]
fn validate_outer_size(
    outer_size: &[usize],
    required_size: &[usize],
    ndim: usize,
) -> Result<()> {
    if outer_size.len() != ndim {
        return Err(Error::OuterSizeLengthMismatch {
            expected: ndim,
            actual: outer_size.len(),
        });
    }
    for i in 0..ndim {
        if outer_size[i] < required_size[i] {
            return Err(Error::OuterSizeTooSmall {
                dim: i,
                outer_size: outer_size[i],
                shape_size: required_size[i],
            });
        }
    }
    Ok(())
}

fn usize_to_c_int(value: usize, field: &'static str) -> Result<c_int> {
    i32::try_from(value)
        .map(|v| v as c_int)
        .map_err(|_| Error::ValueOutOfRange { field, value })
}

fn usize_slice_to_c_int_vec(values: &[usize], field: &'static str) -> Result<Vec<c_int>> {
    values
        .iter()
        .copied()
        .map(|v| usize_to_c_int(v, field))
        .collect()
}

// HPTT's C++ core does not accept numThreads == 0: it triggers an
// "Internal error: primefactorization for 0" and calls exit(-1) inside
// createPlan. Reject 0 at the Rust boundary with a recoverable error.
fn validate_num_threads(num_threads: usize) -> Result<c_int> {
    if num_threads == 0 {
        return Err(Error::NumThreadsZero);
    }
    usize_to_c_int(num_threads, "num_threads")
}

/// Dimension arguments and thread count of one HPTT call.
///
/// Every array has `dim` elements, and `dim` and every extent are at least 1.
#[derive(Debug, PartialEq, Eq)]
struct HpttDims {
    perm: Vec<c_int>,
    shape: Vec<c_int>,
    outer_a: Option<Vec<c_int>>,
    outer_b: Option<Vec<c_int>>,
    dim: c_int,
    num_threads: c_int,
}

/// Convert validated dimension arguments for HPTT, and validate and convert the thread count.
///
/// `None` means there is no element to write.
///
/// HPTT's `Transpose::verifyParameter` calls `exit(-1)` for `dim < 1` and for an extent
/// below 1, so neither may reach it. A rank-0 tensor is passed as shape `[1]`, which has
/// the same single element.
fn hptt_dims(
    perm: &[usize],
    shape: &[usize],
    outer: Option<(&[usize], &[usize])>,
    num_threads: usize,
) -> Result<Option<HpttDims>> {
    let perm_c = usize_slice_to_c_int_vec(perm, "perm element")?;
    let shape_c = usize_slice_to_c_int_vec(shape, "shape element")?;
    let (outer_a, outer_b) = match outer {
        Some((a, b)) => (
            Some(usize_slice_to_c_int_vec(a, "outer_size_a element")?),
            Some(usize_slice_to_c_int_vec(b, "outer_size_b element")?),
        ),
        None => (None, None),
    };
    let dim = usize_to_c_int(shape.len(), "shape length")?;
    let num_threads = validate_num_threads(num_threads)?;

    if shape.contains(&0) {
        return Ok(None);
    }

    let dims = if shape.is_empty() {
        HpttDims {
            perm: vec![0],
            shape: vec![1],
            outer_a: outer_a.map(|_| vec![1]),
            outer_b: outer_b.map(|_| vec![1]),
            dim: 1,
            num_threads,
        }
    } else {
        HpttDims {
            perm: perm_c,
            shape: shape_c,
            outer_a,
            outer_b,
            dim,
            num_threads,
        }
    };

    let len = dims.shape.len();
    assert!(len >= 1 && dims.dim as usize == len && dims.perm.len() == len);
    for extents in [
        Some(&dims.shape),
        dims.outer_a.as_ref(),
        dims.outer_b.as_ref(),
    ] {
        assert!(extents.is_none_or(|e| e.len() == len && e.iter().all(|&n| n >= 1)));
    }
    Ok(Some(dims))
}

/// Pointer to the array, or null, which HPTT reads as "no outer size".
fn optional_ptr(values: &Option<Vec<c_int>>) -> *const c_int {
    values.as_ref().map_or(std::ptr::null(), |v| v.as_ptr())
}

type RealKernel<T> = unsafe extern "C" fn(
    perm: *const c_int,
    dim: c_int,
    alpha: T,
    a: *const T,
    size_a: *const c_int,
    outer_size_a: *const c_int,
    beta: T,
    b: *mut T,
    outer_size_b: *const c_int,
    num_threads: c_int,
    use_row_major: c_int,
);

type ComplexKernel<T> = unsafe extern "C" fn(
    perm: *const c_int,
    dim: c_int,
    alpha: T,
    conj_a: bool,
    a: *const T,
    size_a: *const c_int,
    outer_size_a: *const c_int,
    beta: T,
    b: *mut T,
    outer_size_b: *const c_int,
    num_threads: c_int,
    use_row_major: c_int,
);

/// HPTT's C function for one element type, with the conjugation flag that only the
/// complex functions take.
enum Kernel<T> {
    Real(RealKernel<T>),
    Complex(ComplexKernel<T>, bool),
}

/// One transpose call. `outer` holds the outer sizes of the input and the output.
struct Transpose<'a, T> {
    perm: &'a [usize],
    alpha: T,
    input: &'a [T],
    shape: &'a [usize],
    outer: Option<(&'a [usize], &'a [usize])>,
    beta: T,
    output: &'a mut [T],
    num_threads: usize,
    order: MemoryOrder,
    kernel: Kernel<T>,
}

impl<T> Transpose<'_, T> {
    /// Check the arguments, then call HPTT if there is an element to write.
    ///
    /// Without outer sizes, each buffer must have exactly as many elements as the tensor.
    /// With them, it must have at least the product of its outer sizes.
    fn run(self) -> Result<()> {
        validate_permutation(self.perm, self.shape)?;
        if let Some((outer_a, outer_b)) = self.outer {
            let ndim = self.shape.len();
            validate_outer_size(outer_a, self.shape, ndim)?;
            let permuted_shape: Vec<usize> = self.perm.iter().map(|&p| self.shape[p]).collect();
            validate_outer_size(outer_b, &permuted_shape, ndim)?;
        }

        let (extents_a, extents_b) = self.outer.unwrap_or((self.shape, self.shape));
        for (extents, actual) in [
            (extents_a, self.input.len()),
            (extents_b, self.output.len()),
        ] {
            let expected = total_elements(extents)?;
            if actual < expected || (self.outer.is_none() && actual != expected) {
                return Err(Error::BufferSizeMismatch { expected, actual });
            }
        }

        let Some(dims) = hptt_dims(self.perm, self.shape, self.outer, self.num_threads)? else {
            return Ok(());
        };
        let outer_a = optional_ptr(&dims.outer_a);
        let outer_b = optional_ptr(&dims.outer_b);
        let row_major = self.order.to_hptt_flag();

        // SAFETY: every array in `dims` has `dims.dim` elements, and both buffers were
        // checked above to hold the elements that the sizes describe.
        unsafe {
            match self.kernel {
                Kernel::Real(transpose) => transpose(
                    dims.perm.as_ptr(),
                    dims.dim,
                    self.alpha,
                    self.input.as_ptr(),
                    dims.shape.as_ptr(),
                    outer_a,
                    self.beta,
                    self.output.as_mut_ptr(),
                    outer_b,
                    dims.num_threads,
                    row_major,
                ),
                Kernel::Complex(transpose, conj) => transpose(
                    dims.perm.as_ptr(),
                    dims.dim,
                    self.alpha,
                    conj,
                    self.input.as_ptr(),
                    dims.shape.as_ptr(),
                    outer_a,
                    self.beta,
                    self.output.as_mut_ptr(),
                    outer_b,
                    dims.num_threads,
                    row_major,
                ),
            }
        }

        Ok(())
    }
}

/// Transpose a double-precision (f64) tensor
///
/// Performs the operation: `B[perm] = alpha * A + beta * B[perm]`
///
/// # Arguments
///
/// * `perm` - Permutation of dimensions (e.g., `[1, 0, 2]` swaps first two dimensions)
/// * `alpha` - Scaling factor for input tensor
/// * `input` - Input tensor data in row-major or column-major order
/// * `shape` - Shape of input tensor
/// * `beta` - Scaling factor for output (0.0 to overwrite, 1.0 to accumulate)
/// * `output` - Output tensor buffer (must be pre-allocated)
/// * `num_threads` - Number of OpenMP threads (must be >= 1; 0 is rejected)
/// * `order` - Memory layout order (row-major or column-major)
///
/// # Rank 0 and zero extents
///
/// An empty `shape` is a rank-0 tensor, whose single element is transposed like any other.
/// If an extent in `shape` is 0, there is no element to write: once the arguments pass the
/// checks below, the call returns `Ok(())` and leaves `output` unchanged.
///
/// # Errors
///
/// Returns an error if:
/// - Permutation length doesn't match shape length
/// - Permutation is invalid
/// - The element count overflows `usize`
/// - Buffer sizes don't match tensor size
/// - An extent, the rank or `num_threads` doesn't fit in a C `int`
/// - `num_threads` is 0
pub fn transpose_f64(
    perm: &[usize],
    alpha: f64,
    input: &[f64],
    shape: &[usize],
    beta: f64,
    output: &mut [f64],
    num_threads: usize,
    order: MemoryOrder,
) -> Result<()> {
    Transpose {
        perm,
        alpha,
        input,
        shape,
        outer: None,
        beta,
        output,
        num_threads,
        order,
        kernel: Kernel::Real(ffi::dTensorTranspose),
    }
    .run()
}

/// Transpose a sub-tensor of a double-precision (f64) tensor
///
/// Same as `transpose_f64` but operates on a sub-tensor within a larger allocation.
/// `outer_size_a` and `outer_size_b` specify the allocated (padded) dimensions of the
/// input and output buffers respectively. Each `outer_size[i]` must be >= the
/// corresponding shape dimension.
pub fn transpose_f64_sub(
    perm: &[usize],
    alpha: f64,
    input: &[f64],
    shape: &[usize],
    outer_size_a: &[usize],
    beta: f64,
    output: &mut [f64],
    outer_size_b: &[usize],
    num_threads: usize,
    order: MemoryOrder,
) -> Result<()> {
    Transpose {
        perm,
        alpha,
        input,
        shape,
        outer: Some((outer_size_a, outer_size_b)),
        beta,
        output,
        num_threads,
        order,
        kernel: Kernel::Real(ffi::dTensorTranspose),
    }
    .run()
}

/// Transpose a single-precision (f32) tensor
///
/// Same as `transpose_f64` but for single-precision floats.
pub fn transpose_f32(
    perm: &[usize],
    alpha: f32,
    input: &[f32],
    shape: &[usize],
    beta: f32,
    output: &mut [f32],
    num_threads: usize,
    order: MemoryOrder,
) -> Result<()> {
    Transpose {
        perm,
        alpha,
        input,
        shape,
        outer: None,
        beta,
        output,
        num_threads,
        order,
        kernel: Kernel::Real(ffi::sTensorTranspose),
    }
    .run()
}

/// Transpose a sub-tensor of a single-precision (f32) tensor
///
/// Same as `transpose_f32` but operates on a sub-tensor within a larger allocation.
pub fn transpose_f32_sub(
    perm: &[usize],
    alpha: f32,
    input: &[f32],
    shape: &[usize],
    outer_size_a: &[usize],
    beta: f32,
    output: &mut [f32],
    outer_size_b: &[usize],
    num_threads: usize,
    order: MemoryOrder,
) -> Result<()> {
    Transpose {
        perm,
        alpha,
        input,
        shape,
        outer: Some((outer_size_a, outer_size_b)),
        beta,
        output,
        num_threads,
        order,
        kernel: Kernel::Real(ffi::sTensorTranspose),
    }
    .run()
}

/// Transpose a single-precision complex (Complex32) tensor
///
/// Same as `transpose_f32` but for single-precision complex numbers.
pub fn transpose_c32(
    perm: &[usize],
    alpha: Complex32,
    input: &[Complex32],
    shape: &[usize],
    beta: Complex32,
    output: &mut [Complex32],
    num_threads: usize,
    conj: bool,
    order: MemoryOrder,
) -> Result<()> {
    Transpose {
        perm,
        alpha,
        input,
        shape,
        outer: None,
        beta,
        output,
        num_threads,
        order,
        kernel: Kernel::Complex(ffi::cTensorTranspose, conj),
    }
    .run()
}

/// Transpose a sub-tensor of a single-precision complex (Complex32) tensor
///
/// Same as `transpose_c32` but operates on a sub-tensor within a larger allocation.
pub fn transpose_c32_sub(
    perm: &[usize],
    alpha: Complex32,
    input: &[Complex32],
    shape: &[usize],
    outer_size_a: &[usize],
    beta: Complex32,
    output: &mut [Complex32],
    outer_size_b: &[usize],
    num_threads: usize,
    conj: bool,
    order: MemoryOrder,
) -> Result<()> {
    Transpose {
        perm,
        alpha,
        input,
        shape,
        outer: Some((outer_size_a, outer_size_b)),
        beta,
        output,
        num_threads,
        order,
        kernel: Kernel::Complex(ffi::cTensorTranspose, conj),
    }
    .run()
}

/// Transpose a double-precision complex (Complex64) tensor
///
/// Same as `transpose_f64` but for double-precision complex numbers.
pub fn transpose_c64(
    perm: &[usize],
    alpha: Complex64,
    input: &[Complex64],
    shape: &[usize],
    beta: Complex64,
    output: &mut [Complex64],
    num_threads: usize,
    conj: bool,
    order: MemoryOrder,
) -> Result<()> {
    Transpose {
        perm,
        alpha,
        input,
        shape,
        outer: None,
        beta,
        output,
        num_threads,
        order,
        kernel: Kernel::Complex(ffi::zTensorTranspose, conj),
    }
    .run()
}

/// Transpose a sub-tensor of a double-precision complex (Complex64) tensor
///
/// Same as `transpose_c64` but operates on a sub-tensor within a larger allocation.
pub fn transpose_c64_sub(
    perm: &[usize],
    alpha: Complex64,
    input: &[Complex64],
    shape: &[usize],
    outer_size_a: &[usize],
    beta: Complex64,
    output: &mut [Complex64],
    outer_size_b: &[usize],
    num_threads: usize,
    conj: bool,
    order: MemoryOrder,
) -> Result<()> {
    Transpose {
        perm,
        alpha,
        input,
        shape,
        outer: Some((outer_size_a, outer_size_b)),
        beta,
        output,
        num_threads,
        order,
        kernel: Kernel::Complex(ffi::zTensorTranspose, conj),
    }
    .run()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cmp::Ordering;
    use std::ops::{Add, Mul};

    #[test]
    fn test_validate_permutation() {
        assert!(validate_permutation(&[0, 1, 2], &[2, 3, 4]).is_ok());
        assert!(validate_permutation(&[1, 0, 2], &[2, 3, 4]).is_ok());
        assert!(validate_permutation(&[2, 1, 0], &[2, 3, 4]).is_ok());

        // Dimension mismatch
        assert!(validate_permutation(&[0, 1], &[2, 3, 4]).is_err());

        // Invalid permutation (duplicate)
        assert!(validate_permutation(&[0, 0, 2], &[2, 3, 4]).is_err());

        // Invalid permutation (out of range)
        assert!(validate_permutation(&[0, 1, 3], &[2, 3, 4]).is_err());
    }

    #[test]
    fn test_total_elements() {
        assert_eq!(total_elements(&[2, 3, 4]).unwrap(), 24);
        assert_eq!(total_elements(&[10]).unwrap(), 10);
        assert_eq!(total_elements(&[]).unwrap(), 1);
    }

    #[test]
    fn test_total_elements_overflow() {
        let shape = [usize::MAX, 2];
        assert!(matches!(
            total_elements(&shape),
            Err(Error::ElementCountOverflow)
        ));
    }

    #[test]
    fn test_usize_to_c_int_range_check() {
        let too_large = i32::MAX as usize + 1;
        assert!(matches!(
            usize_to_c_int(too_large, "num_threads"),
            Err(Error::ValueOutOfRange {
                field: "num_threads",
                value
            }) if value == too_large
        ));
    }

    #[test]
    fn test_num_threads_zero_rejected() {
        let input = vec![0.0; 6];
        let mut output = vec![0.0; 6];
        let result = transpose_f64(
            &[1, 0],
            1.0,
            &input,
            &[2, 3],
            0.0,
            &mut output,
            0,
            MemoryOrder::RowMajor,
        );
        assert!(matches!(result, Err(Error::NumThreadsZero)));
    }

    // Contract: README's install snippet must advertise the same major.minor
    // as the crate version. Guards against silent drift between Cargo.toml
    // and README when we cut a release.
    #[test]
    fn readme_install_version_matches_crate_version() {
        let readme = include_str!("../README.md");
        let version = env!("CARGO_PKG_VERSION");
        let major_minor = version
            .rsplit_once('.')
            .expect("CARGO_PKG_VERSION missing '.'")
            .0;
        let expected = format!("hptt = \"{}\"", major_minor);
        assert!(
            readme.contains(&expected),
            "README install snippet should contain `{}` (crate version is {}), \
             but it does not. Update README.md to match Cargo.toml.",
            expected,
            version
        );
    }

    #[test]
    fn test_transpose_f64_2d() {
        let input = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut output = vec![0.0; input.len()];

        transpose_f64(&[1, 0], 1.0, &input, &[2, 3], 0.0, &mut output, 1, MemoryOrder::RowMajor)
            .unwrap();

        assert_eq!(output, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn test_transpose_c32_2d() {
        let input = vec![
            Complex32::new(1.0, 10.0),
            Complex32::new(2.0, 20.0),
            Complex32::new(3.0, 30.0),
            Complex32::new(4.0, 40.0),
        ];
        let mut output = vec![Complex32::new(0.0, 0.0); input.len()];

        transpose_c32(
            &[1, 0],
            Complex32::new(1.0, 0.0),
            &input,
            &[2, 2],
            Complex32::new(0.0, 0.0),
            &mut output,
            1,
            false,
            MemoryOrder::RowMajor,
        )
        .unwrap();

        assert_eq!(
            output,
            vec![
                Complex32::new(1.0, 10.0),
                Complex32::new(3.0, 30.0),
                Complex32::new(2.0, 20.0),
                Complex32::new(4.0, 40.0),
            ]
        );
    }

    #[test]
    fn test_transpose_c32_2d_conj() {
        let input = vec![
            Complex32::new(1.0, 10.0),
            Complex32::new(2.0, 20.0),
            Complex32::new(3.0, 30.0),
            Complex32::new(4.0, 40.0),
        ];
        let mut output = vec![Complex32::new(0.0, 0.0); input.len()];

        transpose_c32(
            &[1, 0],
            Complex32::new(1.0, 0.0),
            &input,
            &[2, 2],
            Complex32::new(0.0, 0.0),
            &mut output,
            1,
            true,
            MemoryOrder::RowMajor,
        )
        .unwrap();

        // Conjugate transpose: transpose + negate imaginary parts
        assert_eq!(
            output,
            vec![
                Complex32::new(1.0, -10.0),
                Complex32::new(3.0, -30.0),
                Complex32::new(2.0, -20.0),
                Complex32::new(4.0, -40.0),
            ]
        );
    }

    #[test]
    fn test_transpose_f64_sub_2d() {
        // 2x3 sub-tensor within a 4x5 allocation (row-major)
        // Logical data:
        //   [[1, 2, 3],
        //    [4, 5, 6]]
        // Stored in 4x5 buffer with padding
        let mut input = vec![0.0; 4 * 5];
        // Row 0: indices 0..3
        input[0] = 1.0;
        input[1] = 2.0;
        input[2] = 3.0;
        // Row 1: indices 5..8 (stride 5)
        input[5] = 4.0;
        input[6] = 5.0;
        input[7] = 6.0;

        // Output: 3x2 sub-tensor within a 5x4 allocation
        let mut output = vec![0.0; 5 * 4];

        transpose_f64_sub(
            &[1, 0],
            1.0,
            &input,
            &[2, 3],
            &[4, 5],
            0.0,
            &mut output,
            &[5, 4],
            1,
            MemoryOrder::RowMajor,
        )
        .unwrap();

        // Expected transposed 3x2 in 5x4 buffer (stride 4):
        //   [[1, 4],
        //    [2, 5],
        //    [3, 6]]
        assert_eq!(output[0], 1.0);
        assert_eq!(output[1], 4.0);
        assert_eq!(output[4], 2.0);
        assert_eq!(output[5], 5.0);
        assert_eq!(output[8], 3.0);
        assert_eq!(output[9], 6.0);
    }

    #[test]
    fn test_transpose_sub_outer_size_too_small() {
        let input = vec![0.0; 20];
        let mut output = vec![0.0; 20];

        let result = transpose_f64_sub(
            &[1, 0],
            1.0,
            &input,
            &[2, 3],
            &[1, 5], // outer_size_a[0]=1 < shape[0]=2
            0.0,
            &mut output,
            &[5, 4],
            1,
            MemoryOrder::RowMajor,
        );

        assert!(matches!(
            result,
            Err(Error::OuterSizeTooSmall {
                dim: 0,
                outer_size: 1,
                shape_size: 2,
            })
        ));
    }

    #[test]
    fn test_transpose_sub_outer_size_length_mismatch() {
        let input = vec![0.0; 20];
        let mut output = vec![0.0; 20];

        let result = transpose_f64_sub(
            &[1, 0],
            1.0,
            &input,
            &[2, 3],
            &[4, 5, 6], // length 3 != ndim 2
            0.0,
            &mut output,
            &[5, 4],
            1,
            MemoryOrder::RowMajor,
        );

        assert!(matches!(
            result,
            Err(Error::OuterSizeLengthMismatch {
                expected: 2,
                actual: 3,
            })
        ));
    }

    /// Arguments of one transpose call; `outer` selects the `_sub` function.
    struct Call<'a, T> {
        perm: &'a [usize],
        shape: &'a [usize],
        outer: Option<(&'a [usize], &'a [usize])>,
        alpha: T,
        beta: T,
        num_threads: usize,
        conj: bool,
        order: MemoryOrder,
    }

    /// A row-major call on one thread, without conjugation.
    fn simple_call<'a, T>(
        perm: &'a [usize],
        shape: &'a [usize],
        outer: Option<(&'a [usize], &'a [usize])>,
        alpha: T,
        beta: T,
    ) -> Call<'a, T> {
        Call {
            perm,
            shape,
            outer,
            alpha,
            beta,
            num_threads: 1,
            conj: false,
            order: MemoryOrder::RowMajor,
        }
    }

    /// One interface to the eight public functions. Real types ignore `im` and `conj`.
    trait Element:
        Copy + PartialEq + std::fmt::Debug + Add<Output = Self> + Mul<Output = Self>
    {
        const COMPLEX: bool;
        fn new(re: f32, im: f32) -> Self;
        fn transpose(call: &Call<Self>, input: &[Self], output: &mut [Self]) -> Result<()>;
    }

    macro_rules! impl_element {
        ($t:ty, $complex:expr, $new:expr, $full:ident, $sub:ident $(, $conj:ident)?) => {
            impl Element for $t {
                const COMPLEX: bool = $complex;
                fn new(re: f32, im: f32) -> Self {
                    $new(re, im)
                }
                fn transpose(c: &Call<Self>, input: &[Self], output: &mut [Self]) -> Result<()> {
                    match c.outer {
                        None => $full(
                            c.perm, c.alpha, input, c.shape, c.beta, output,
                            c.num_threads, $(c.$conj,)? c.order,
                        ),
                        Some((a, b)) => $sub(
                            c.perm, c.alpha, input, c.shape, a, c.beta, output, b,
                            c.num_threads, $(c.$conj,)? c.order,
                        ),
                    }
                }
            }
        };
    }
    impl_element!(f32, false, |re, _| re, transpose_f32, transpose_f32_sub);
    impl_element!(
        f64,
        false,
        |re, _| f64::from(re),
        transpose_f64,
        transpose_f64_sub
    );
    impl_element!(
        Complex32,
        true,
        Complex32::new,
        transpose_c32,
        transpose_c32_sub,
        conj
    );
    impl_element!(
        Complex64,
        true,
        |re, im| Complex64::new(f64::from(re), f64::from(im)),
        transpose_c64,
        transpose_c64_sub,
        conj
    );

    /// Run a generic check for all four element types.
    macro_rules! for_each_element {
        ($check:ident) => {
            $check::<f32>();
            $check::<f64>();
            $check::<Complex32>();
            $check::<Complex64>();
        };
    }

    const ORDERS: [MemoryOrder; 2] = [MemoryOrder::RowMajor, MemoryOrder::ColumnMajor];

    #[test]
    fn zero_extent_writes_nothing() {
        fn check<T: Element>() {
            const MAX: usize = i32::MAX as usize;
            let (alpha, beta) = (T::new(2.0, 0.0), T::new(5.0, 0.0));
            for (perm, shape) in [
                (&[0][..], &[0][..]),
                (&[1, 0], &[0, 3]),
                (&[1, 0], &[3, 0]),
                (&[2, 0, 1], &[2, 0, 3]),
                // The extents before the 0 overflow usize when multiplied.
                (&[3, 2, 1, 0], &[MAX, MAX, MAX, 0]),
            ] {
                let call = simple_call(perm, shape, None, alpha, beta);
                assert_eq!(T::transpose(&call, &[], &mut []), Ok(()));
            }

            let input = [T::new(3.0, 0.0); 20];
            let mut output = [T::new(7.0, 0.0); 8];
            let outer = Some((&[4, 5][..], &[4, 2][..]));
            let call = simple_call(&[1, 0], &[0, 3], outer, alpha, beta);
            assert_eq!(T::transpose(&call, &input, &mut output), Ok(()));
            assert_eq!(output, [T::new(7.0, 0.0); 8]);
        }
        for_each_element!(check);
    }

    #[test]
    fn rank_zero_transposes_its_single_element() {
        fn check<T: Element>() {
            for outer in [None, Some((&[][..], &[][..]))] {
                for order in ORDERS {
                    for num_threads in [1, 4] {
                        for conj in [false, true] {
                            let call = Call {
                                perm: &[],
                                shape: &[],
                                outer,
                                alpha: T::new(2.0, 3.0),
                                beta: T::new(if T::COMPLEX { 0.0 } else { 5.0 }, 1.0),
                                num_threads,
                                conj,
                                order,
                            };
                            let (input, initial, expected) = match (T::COMPLEX, conj) {
                                // 2 * 3 + 5 * 7
                                (false, _) => ((3.0, 0.0), (7.0, 0.0), (41.0, 0.0)),
                                // (2+3i)(1+2i) + i(5+7i)
                                (true, false) => ((1.0, 2.0), (5.0, 7.0), (-11.0, 12.0)),
                                // (2+3i)(1-2i) + i(5+7i)
                                (true, true) => ((1.0, 2.0), (5.0, 7.0), (1.0, 4.0)),
                            };
                            let mut output = [T::new(initial.0, initial.1)];
                            let result =
                                T::transpose(&call, &[T::new(input.0, input.1)], &mut output);
                            assert_eq!(result, Ok(()));
                            assert_eq!(output, [T::new(expected.0, expected.1)]);
                        }
                    }
                }
            }
        }
        for_each_element!(check);
    }

    #[test]
    fn rank_zero_with_zero_beta_ignores_the_old_output() {
        fn check<T: Element>() {
            for outer in [None, Some((&[][..], &[][..]))] {
                let call = simple_call(&[], &[], outer, T::new(2.0, 0.0), T::new(0.0, 0.0));
                let mut output = [T::new(f32::NAN, f32::NAN)];
                assert_eq!(
                    T::transpose(&call, &[T::new(3.0, 4.0)], &mut output),
                    Ok(())
                );
                assert_eq!(output, [T::new(6.0, 8.0)]);
            }
        }
        for_each_element!(check);
    }

    #[test]
    fn degenerate_shapes_still_reject_invalid_arguments() {
        type Outer<'a> = Option<(&'a [usize], &'a [usize])>;
        fn check(
            perm: &[usize],
            shape: &[usize],
            outer: Outer,
            num_threads: usize,
            lengths: (usize, usize),
            expected: Error,
        ) {
            type Args<'a> = (&'a [usize], &'a [usize], Outer<'a>, usize);
            fn run<T: Element>(args: Args, (input_len, output_len): (usize, usize)) -> Result<()> {
                let (perm, shape, outer, num_threads) = args;
                let (one, zero) = (T::new(1.0, 0.0), T::new(0.0, 0.0));
                let call = Call {
                    num_threads,
                    ..simple_call(perm, shape, outer, one, zero)
                };
                T::transpose(&call, &vec![one; input_len], &mut vec![zero; output_len])
            }
            for run in [run::<f32>, run::<f64>, run::<Complex32>, run::<Complex64>] {
                let result = run((perm, shape, outer, num_threads), lengths);
                assert_eq!(result, Err(expected.clone()));
            }
        }
        let size = |expected, actual| Error::BufferSizeMismatch { expected, actual };
        let range = |field, value| Error::ValueOutOfRange { field, value };
        let big = i32::MAX as usize + 1;

        check(&[], &[], None, 0, (1, 1), Error::NumThreadsZero);
        check(&[], &[], None, 1, (2, 1), size(1, 2));
        check(&[], &[], None, 1, (1, 0), size(1, 0));
        check(&[], &[], Some((&[], &[])), 0, (1, 1), Error::NumThreadsZero);
        check(&[], &[], Some((&[], &[])), 1, (0, 1), size(1, 0));
        let length = Error::OuterSizeLengthMismatch {
            expected: 0,
            actual: 1,
        };
        check(&[], &[], Some((&[1], &[])), 1, (1, 1), length);

        check(&[1, 0], &[0, 3], None, 0, (0, 0), Error::NumThreadsZero);
        check(&[1, 0], &[0, 3], None, 1, (1, 0), size(0, 1));
        check(
            &[1, 0],
            &[0, big],
            None,
            1,
            (0, 0),
            range("shape element", big),
        );
        let outer = Some((&[4, 5][..], &[4, 2][..]));
        check(&[1, 0], &[0, 3], outer, 0, (20, 8), Error::NumThreadsZero);
        check(&[1, 0], &[0, 3], outer, 1, (20, 7), size(8, 7));
        // An outer size is converted before the thread count is checked.
        let outer = Some((&[0, big][..], &[4, 2][..]));
        check(
            &[1, 0],
            &[0, 3],
            outer,
            0,
            (0, 8),
            range("outer_size_a element", big),
        );
    }

    #[test]
    fn hptt_dims_match_their_dim() {
        let rank_zero = hptt_dims(&[], &[], Some((&[], &[])), 4).unwrap().unwrap();
        assert_eq!(
            rank_zero,
            HpttDims {
                perm: vec![0],
                shape: vec![1],
                outer_a: Some(vec![1]),
                outer_b: Some(vec![1]),
                dim: 1,
                num_threads: 4,
            }
        );
        let ordinary = hptt_dims(&[1, 0], &[2, 3], Some((&[4, 5], &[6, 7])), 2);
        assert_eq!(
            ordinary.unwrap().unwrap(),
            HpttDims {
                perm: vec![1, 0],
                shape: vec![2, 3],
                outer_a: Some(vec![4, 5]),
                outer_b: Some(vec![6, 7]),
                dim: 2,
                num_threads: 2,
            }
        );
        let dense = hptt_dims(&[], &[], None, 1).unwrap().unwrap();
        assert_eq!((dense.outer_a, dense.outer_b), (None, None));
    }

    #[test]
    fn dense_tensor_moves_every_element() {
        fn check<T: Element>() {
            let at = |x: f32| T::new(x, 0.0);
            let input = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0].map(at);
            for (order, expected) in [
                // [[1, 2, 3], [4, 5, 6]] becomes [[1, 4], [2, 5], [3, 6]]
                (MemoryOrder::RowMajor, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]),
                // [[1, 3, 5], [2, 4, 6]] becomes [[1, 2], [3, 4], [5, 6]]
                (MemoryOrder::ColumnMajor, [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]),
            ] {
                let call = Call {
                    order,
                    ..simple_call(&[1, 0], &[2, 3], None, at(1.0), at(0.0))
                };
                let mut output = [at(-1.0); 6];
                assert_eq!(T::transpose(&call, &input, &mut output), Ok(()));
                assert_eq!(output, expected.map(at));
            }
        }
        for_each_element!(check);
    }

    #[test]
    fn output_outer_size_is_checked_against_the_permuted_shape() {
        let check = |outer_b: &[usize], expected: Error| {
            let outer = Some((&[2, 3][..], outer_b));
            let call = simple_call(&[1, 0], &[2, 3], outer, 1.0, 0.0);
            let result = f64::transpose(&call, &[1.0; 6], &mut [0.0; 24]);
            assert_eq!(result, Err(expected));
        };
        // The permuted shape is [3, 2].
        let too_small = |dim, outer_size, shape_size| Error::OuterSizeTooSmall {
            dim,
            outer_size,
            shape_size,
        };
        check(&[2, 3], too_small(0, 2, 3));
        check(&[3, 1], too_small(1, 1, 2));
        let length = Error::OuterSizeLengthMismatch {
            expected: 2,
            actual: 3,
        };
        check(&[3, 2, 4], length);
    }

    #[test]
    fn padded_sub_tensor_uses_both_outer_sizes() {
        fn check<T: Element>() {
            let at = |x: f32| T::new(x, 0.0);
            // [[1, 2, 3], [4, 5, 6]] inside a 4x5 allocation; 9 marks the padding.
            // Both buffers are longer than their allocations.
            let mut input = [at(9.0); 21];
            for (row, values) in [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]].iter().enumerate() {
                for (col, &x) in values.iter().enumerate() {
                    input[row * 5 + col] = at(x);
                }
            }
            let mut output = [at(-1.0); 22];
            let outer = Some((&[4, 5][..], &[5, 4][..]));
            let call = simple_call(&[1, 0], &[2, 3], outer, at(1.0), at(0.0));
            assert_eq!(T::transpose(&call, &input, &mut output), Ok(()));

            // [[1, 4], [2, 5], [3, 6]] inside a 5x4 allocation
            let mut expected = [at(-1.0); 22];
            for (row, values) in [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]].iter().enumerate() {
                for (col, &x) in values.iter().enumerate() {
                    expected[row * 4 + col] = at(x);
                }
            }
            assert_eq!(output, expected);
        }
        for_each_element!(check);
    }

    /// One call compared with direct evaluation. If `padded` is false, it goes to the function
    /// without outer sizes, and `outer_a` and `outer_b` are the extents of the tensors.
    #[derive(Debug)]
    struct Case {
        perm: Vec<usize>,
        shape: Vec<usize>,
        outer_a: Vec<usize>,
        outer_b: Vec<usize>,
        padded: bool,
        num_threads: usize,
        conj: bool,
        beta_is_zero: bool,
        order: MemoryOrder,
    }

    impl Case {
        /// A padded column-major call on one thread, with conjugation and a nonzero `beta`.
        fn padded(perm: &[usize], shape: &[usize], outer_a: &[usize], outer_b: &[usize]) -> Self {
            Case {
                perm: perm.to_vec(),
                shape: shape.to_vec(),
                outer_a: outer_a.to_vec(),
                outer_b: outer_b.to_vec(),
                padded: true,
                num_threads: 1,
                conj: true,
                beta_is_zero: false,
                order: MemoryOrder::ColumnMajor,
            }
        }

        /// Whether two of the indices that HPTT keeps have stride 1 in the same tensor.
        /// HPTT drops an index of extent 1 that is padded in neither tensor.
        fn shares_unit_stride(&self) -> bool {
            let strides_a = strides(&self.outer_a, self.order);
            let strides_b = strides(&self.outer_b, self.order);
            let kept: Vec<(usize, usize)> = (0..self.perm.len())
                .map(|pos| (self.perm[pos], pos))
                .filter(|&(i, pos)| {
                    (self.shape[i], self.outer_a[i], self.outer_b[pos]) != (1, 1, 1)
                })
                .collect();
            kept.iter().filter(|&&(i, _)| strides_a[i] == 1).count() > 1
                || kept.iter().filter(|&&(_, pos)| strides_b[pos] == 1).count() > 1
        }
    }

    fn strides(extents: &[usize], order: MemoryOrder) -> Vec<usize> {
        let mut strides = vec![1; extents.len()];
        let mut stride = 1;
        for k in 0..extents.len() {
            let i = match order {
                MemoryOrder::ColumnMajor => k,
                MemoryOrder::RowMajor => extents.len() - 1 - k,
            };
            strides[i] = stride;
            stride *= extents[i];
        }
        strides
    }

    /// Compare a call with `alpha * A + beta * B` evaluated element by element, where `A` is
    /// conjugated if `conj` is set. The rest of the output allocation and a margin on both
    /// sides of it must keep their values.
    ///
    /// The elements of the tensors are small integers, so the results are exact. The rest of
    /// the input is NaN, and so are the old elements of the output if `beta` is 0, so that
    /// reading them gives a wrong result.
    fn assert_matches_direct_evaluation<T: Element>(case: &Case) {
        const MARGIN: usize = 4096;
        let len_a: usize = case.outer_a.iter().product();
        let len_b: usize = case.outer_b.iter().product();
        let strides_a = strides(&case.outer_a, case.order);
        let strides_b = strides(&case.outer_b, case.order);
        let nan = T::new(f32::NAN, f32::NAN);
        let alpha = T::new(2.0, 1.0);
        let beta = match case.beta_is_zero {
            true => T::new(0.0, 0.0),
            false => T::new(3.0, 1.0),
        };

        let mut input = vec![nan; len_a + 2 * MARGIN];
        let mut output = vec![T::new(-7.0, -7.0); len_b + 2 * MARGIN];
        let mut expected = output.clone();
        let mut index = vec![0; case.shape.len()];
        for n in 0..case.shape.iter().product() {
            let a: usize = index.iter().zip(&strides_a).map(|(i, s)| i * s).sum();
            let b: usize = case
                .perm
                .iter()
                .zip(&strides_b)
                .map(|(&p, s)| index[p] * s)
                .sum();
            let (re, im) = ((n % 1009 + 1) as f32, (n % 97) as f32);
            input[MARGIN + a] = T::new(re, im);
            let scaled = alpha * T::new(re, if case.conj { -im } else { im });
            (output[MARGIN + b], expected[MARGIN + b]) = if case.beta_is_zero {
                (nan, scaled)
            } else {
                let old = T::new((n % 89) as f32, 5.0);
                (old, scaled + beta * old)
            };
            for (i, &extent) in index.iter_mut().zip(&case.shape) {
                *i += 1;
                if *i < extent {
                    break;
                }
                *i = 0;
            }
        }

        let call = Call {
            perm: &case.perm,
            shape: &case.shape,
            outer: case
                .padded
                .then_some((&case.outer_a[..], &case.outer_b[..])),
            alpha,
            beta,
            num_threads: case.num_threads,
            conj: case.conj,
            order: case.order,
        };
        let result = T::transpose(
            &call,
            &input[MARGIN..][..len_a],
            &mut output[MARGIN..][..len_b],
        );
        assert_eq!(result, Ok(()));
        let element = std::any::type_name::<T>();
        assert!(output == expected, "wrong output for {element}: {case:?}");
    }

    fn fixed_sub_tensors() -> Vec<Case> {
        // Extent 63 is not a multiple of HPTT's block for any element type (32, 16 or 8
        // elements). The rest is split into a half block, a quarter block and single elements.
        let (small, large) = (&[64, 63][..], &[65, 64][..]);
        let (small_3d, large_3d) = (&[64, 2, 63][..], &[65, 3, 63][..]);

        // Reversing 32 indices, where each of the 30 of extent 1 is padded in one tensor only,
        // makes HPTT keep all of them. Both allocations have the same size.
        let reversed: Vec<usize> = (0..32).rev().collect();
        let mut shape = [1; 32];
        (shape[0], shape[31]) = (3, 5);
        let (mut outer_a, mut outer_b) = (shape, shape);
        outer_b.reverse();
        for i in 1..31 {
            match i % 2 {
                0 => outer_b[31 - i] = 2,
                _ => outer_a[i] = 2,
            }
        }

        vec![
            Case::padded(&[0, 2, 1], &[2, 2, 2], &[2, 2, 2], &[3, 2, 2]),
            Case::padded(&[3, 2, 1, 0], &[1, 7, 9, 1], &[1, 9, 9, 2], &[1, 10, 9, 2]),
            Case::padded(&[1, 0], &[63, 63], small, large),
            Case::padded(&[1, 0], &[63, 63], large, small),
            Case::padded(&[2, 1, 0], &[63, 2, 63], small_3d, large_3d),
            Case::padded(&[2, 1, 0], &[63, 2, 63], large_3d, small_3d),
            // Two indices have stride 1 in the input, or in the output.
            Case::padded(&[1, 0, 2], &[1, 63, 3], &[1, 63, 10], &[63, 2, 3]),
            Case::padded(&[1, 0, 2], &[63, 1, 3], &[63, 2, 3], &[1, 63, 10]),
            Case::padded(&reversed, &shape, &outer_a, &outer_b),
        ]
    }

    #[test]
    fn fixed_sub_tensors_match_direct_evaluation() {
        fn check<T: Element>() {
            for case in fixed_sub_tensors() {
                assert_matches_direct_evaluation::<T>(&case);
            }
        }
        for_each_element!(check);
    }

    /// Xorshift generator, so that every run draws the same cases.
    struct Rng(u64);

    impl Rng {
        fn range(&mut self, low: usize, high: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            low + (self.0 >> 32) as usize % (high - low + 1)
        }

        fn flip(&mut self) -> bool {
            self.range(0, 1) == 1
        }

        fn case(&mut self, padded: bool) -> Case {
            const MAX_LEN: usize = 8000;
            loop {
                let ndim = self.range(1, 6);
                let shape: Vec<usize> = (0..ndim)
                    .map(|_| match self.range(0, 5) {
                        0 | 1 => 1,
                        2..=4 => self.range(2, 5),
                        _ => self.range(6, 70),
                    })
                    .collect();
                let mut perm: Vec<usize> = (0..ndim).collect();
                for i in (1..ndim).rev() {
                    perm.swap(i, self.range(0, i));
                }
                let mut pad = |extent: usize| match padded && self.flip() {
                    true => extent + self.range(1, 3),
                    false => extent,
                };
                let outer_a: Vec<usize> = shape.iter().map(|&n| pad(n)).collect();
                let outer_b: Vec<usize> = perm.iter().map(|&p| pad(shape[p])).collect();
                if [&outer_a, &outer_b]
                    .iter()
                    .any(|o| o.iter().product::<usize>() > MAX_LEN)
                {
                    continue;
                }
                return Case {
                    perm,
                    shape,
                    outer_a,
                    outer_b,
                    padded,
                    num_threads: if self.flip() { 1 } else { self.range(2, 6) },
                    conj: self.flip(),
                    beta_is_zero: self.flip(),
                    order: ORDERS[self.range(0, 1)],
                };
            }
        }
    }

    #[test]
    fn random_sub_tensors_match_direct_evaluation() {
        fn check<T: Element>() {
            let mut rng = Rng(3);
            let (mut sizes, mut shared) = (Vec::new(), 0);
            for _ in 0..500 {
                let case = rng.case(true);
                let len = |outer: &[usize]| outer.iter().product::<usize>();
                sizes.push(len(&case.outer_b).cmp(&len(&case.outer_a)));
                shared += usize::from(case.shares_unit_stride());
                assert_matches_direct_evaluation::<T>(&case);
            }
            // HPTT orders its loops differently for each of these.
            for size in [Ordering::Less, Ordering::Equal, Ordering::Greater] {
                assert!(
                    sizes.contains(&size),
                    "no case with {size:?} output allocation"
                );
            }
            assert!(shared > 0, "no case with a shared unit stride");
        }
        for_each_element!(check);
    }

    #[test]
    fn random_dense_tensors_match_direct_evaluation() {
        fn check<T: Element>() {
            let mut rng = Rng(4);
            for _ in 0..500 {
                assert_matches_direct_evaluation::<T>(&rng.case(false));
            }
        }
        for_each_element!(check);
    }

    /// Two extents whose product, 2229304095, is above `i32::MAX`. In column-major order, HPTT
    /// merges the two dimensions into one if they stay next to each other in the same order and
    /// the first one is not padded.
    const LONG: [usize; 2] = [65535, 34017];

    #[test]
    #[ignore = "needs 27 GB of memory, and a release build to finish in about a minute"]
    fn merged_extent_above_i32_max() {
        assert_matches_direct_evaluation::<f32>(&Case {
            padded: false,
            ..Case::padded(&[0, 1], &LONG, &LONG, &LONG)
        });
    }

    #[test]
    #[ignore = "needs 36 GB of memory, and a release build to finish in about a minute"]
    fn merged_extent_above_i32_max_with_reordering() {
        let [m, n] = LONG;
        // On 32 threads, HPTT splits the merged dimension, and the last part starts above
        // `i32::MAX`.
        for num_threads in [1, 32] {
            assert_matches_direct_evaluation::<f32>(&Case {
                num_threads,
                ..Case::padded(&[1, 2, 0], &[1, m, n], &[2, m, n], &[m, n, 1])
            });
        }
    }

    #[test]
    #[ignore = "needs 18 GB of memory"]
    fn offsets_above_i32_max() {
        for num_threads in [1, 4] {
            assert_matches_direct_evaluation::<f32>(&Case {
                num_threads,
                ..Case::padded(&[0, 1], &[2, 65537], &[65536, 65537], &[2, 65537])
            });
        }
    }
}
