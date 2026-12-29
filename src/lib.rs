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

/// Dimension arguments of one HPTT call.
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

/// Convert validated dimension arguments for HPTT; `None` means there is no element to write.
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
/// - Buffer sizes don't match tensor size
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
    validate_permutation(perm, shape)?;

    let total = total_elements(shape)?;
    if input.len() != total {
        return Err(Error::BufferSizeMismatch {
            expected: total,
            actual: input.len(),
        });
    }
    if output.len() != total {
        return Err(Error::BufferSizeMismatch {
            expected: total,
            actual: output.len(),
        });
    }

    let Some(dims) = hptt_dims(perm, shape, None, num_threads)? else {
        return Ok(());
    };

    // SAFETY: every array in `dims` has `dims.dim` elements, and both buffers were
    // checked above to hold the elements that the sizes describe.
    unsafe {
        ffi::dTensorTranspose(
            dims.perm.as_ptr(),
            dims.dim,
            alpha,
            input.as_ptr(),
            dims.shape.as_ptr(),
            std::ptr::null(), // outerSizeA
            beta,
            output.as_mut_ptr(),
            std::ptr::null(), // outerSizeB
            dims.num_threads,
            order.to_hptt_flag(),
        );
    }

    Ok(())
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
    validate_permutation(perm, shape)?;
    let ndim = shape.len();
    validate_outer_size(outer_size_a, shape, ndim)?;
    let permuted_shape: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
    validate_outer_size(outer_size_b, &permuted_shape, ndim)?;

    let total_a = total_elements(outer_size_a)?;
    if input.len() < total_a {
        return Err(Error::BufferSizeMismatch {
            expected: total_a,
            actual: input.len(),
        });
    }
    let total_b = total_elements(outer_size_b)?;
    if output.len() < total_b {
        return Err(Error::BufferSizeMismatch {
            expected: total_b,
            actual: output.len(),
        });
    }

    let Some(dims) = hptt_dims(perm, shape, Some((outer_size_a, outer_size_b)), num_threads)?
    else {
        return Ok(());
    };

    // SAFETY: every array in `dims` has `dims.dim` elements, and both buffers were
    // checked above to hold the elements that the sizes describe.
    unsafe {
        ffi::dTensorTranspose(
            dims.perm.as_ptr(),
            dims.dim,
            alpha,
            input.as_ptr(),
            dims.shape.as_ptr(),
            optional_ptr(&dims.outer_a),
            beta,
            output.as_mut_ptr(),
            optional_ptr(&dims.outer_b),
            dims.num_threads,
            order.to_hptt_flag(),
        );
    }

    Ok(())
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
    validate_permutation(perm, shape)?;

    let total = total_elements(shape)?;
    if input.len() != total {
        return Err(Error::BufferSizeMismatch {
            expected: total,
            actual: input.len(),
        });
    }
    if output.len() != total {
        return Err(Error::BufferSizeMismatch {
            expected: total,
            actual: output.len(),
        });
    }

    let Some(dims) = hptt_dims(perm, shape, None, num_threads)? else {
        return Ok(());
    };

    // SAFETY: every array in `dims` has `dims.dim` elements, and both buffers were
    // checked above to hold the elements that the sizes describe.
    unsafe {
        ffi::sTensorTranspose(
            dims.perm.as_ptr(),
            dims.dim,
            alpha,
            input.as_ptr(),
            dims.shape.as_ptr(),
            std::ptr::null(),
            beta,
            output.as_mut_ptr(),
            std::ptr::null(),
            dims.num_threads,
            order.to_hptt_flag(),
        );
    }

    Ok(())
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
    validate_permutation(perm, shape)?;
    let ndim = shape.len();
    validate_outer_size(outer_size_a, shape, ndim)?;
    let permuted_shape: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
    validate_outer_size(outer_size_b, &permuted_shape, ndim)?;

    let total_a = total_elements(outer_size_a)?;
    if input.len() < total_a {
        return Err(Error::BufferSizeMismatch {
            expected: total_a,
            actual: input.len(),
        });
    }
    let total_b = total_elements(outer_size_b)?;
    if output.len() < total_b {
        return Err(Error::BufferSizeMismatch {
            expected: total_b,
            actual: output.len(),
        });
    }

    let Some(dims) = hptt_dims(perm, shape, Some((outer_size_a, outer_size_b)), num_threads)?
    else {
        return Ok(());
    };

    // SAFETY: every array in `dims` has `dims.dim` elements, and both buffers were
    // checked above to hold the elements that the sizes describe.
    unsafe {
        ffi::sTensorTranspose(
            dims.perm.as_ptr(),
            dims.dim,
            alpha,
            input.as_ptr(),
            dims.shape.as_ptr(),
            optional_ptr(&dims.outer_a),
            beta,
            output.as_mut_ptr(),
            optional_ptr(&dims.outer_b),
            dims.num_threads,
            order.to_hptt_flag(),
        );
    }

    Ok(())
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
    validate_permutation(perm, shape)?;

    let total = total_elements(shape)?;
    if input.len() != total {
        return Err(Error::BufferSizeMismatch {
            expected: total,
            actual: input.len(),
        });
    }
    if output.len() != total {
        return Err(Error::BufferSizeMismatch {
            expected: total,
            actual: output.len(),
        });
    }

    let Some(dims) = hptt_dims(perm, shape, None, num_threads)? else {
        return Ok(());
    };

    // SAFETY: every array in `dims` has `dims.dim` elements, and both buffers were
    // checked above to hold the elements that the sizes describe.
    unsafe {
        ffi::cTensorTranspose(
            dims.perm.as_ptr(),
            dims.dim,
            alpha,
            conj,
            input.as_ptr(),
            dims.shape.as_ptr(),
            std::ptr::null(),
            beta,
            output.as_mut_ptr(),
            std::ptr::null(),
            dims.num_threads,
            order.to_hptt_flag(),
        );
    }

    Ok(())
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
    validate_permutation(perm, shape)?;
    let ndim = shape.len();
    validate_outer_size(outer_size_a, shape, ndim)?;
    let permuted_shape: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
    validate_outer_size(outer_size_b, &permuted_shape, ndim)?;

    let total_a = total_elements(outer_size_a)?;
    if input.len() < total_a {
        return Err(Error::BufferSizeMismatch {
            expected: total_a,
            actual: input.len(),
        });
    }
    let total_b = total_elements(outer_size_b)?;
    if output.len() < total_b {
        return Err(Error::BufferSizeMismatch {
            expected: total_b,
            actual: output.len(),
        });
    }

    let Some(dims) = hptt_dims(perm, shape, Some((outer_size_a, outer_size_b)), num_threads)?
    else {
        return Ok(());
    };

    // SAFETY: every array in `dims` has `dims.dim` elements, and both buffers were
    // checked above to hold the elements that the sizes describe.
    unsafe {
        ffi::cTensorTranspose(
            dims.perm.as_ptr(),
            dims.dim,
            alpha,
            conj,
            input.as_ptr(),
            dims.shape.as_ptr(),
            optional_ptr(&dims.outer_a),
            beta,
            output.as_mut_ptr(),
            optional_ptr(&dims.outer_b),
            dims.num_threads,
            order.to_hptt_flag(),
        );
    }

    Ok(())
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
    validate_permutation(perm, shape)?;

    let total = total_elements(shape)?;
    if input.len() != total {
        return Err(Error::BufferSizeMismatch {
            expected: total,
            actual: input.len(),
        });
    }
    if output.len() != total {
        return Err(Error::BufferSizeMismatch {
            expected: total,
            actual: output.len(),
        });
    }

    let Some(dims) = hptt_dims(perm, shape, None, num_threads)? else {
        return Ok(());
    };

    // SAFETY: every array in `dims` has `dims.dim` elements, and both buffers were
    // checked above to hold the elements that the sizes describe.
    unsafe {
        ffi::zTensorTranspose(
            dims.perm.as_ptr(),
            dims.dim,
            alpha,
            conj,
            input.as_ptr(),
            dims.shape.as_ptr(),
            std::ptr::null(),
            beta,
            output.as_mut_ptr(),
            std::ptr::null(),
            dims.num_threads,
            order.to_hptt_flag(),
        );
    }

    Ok(())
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
    validate_permutation(perm, shape)?;
    let ndim = shape.len();
    validate_outer_size(outer_size_a, shape, ndim)?;
    let permuted_shape: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
    validate_outer_size(outer_size_b, &permuted_shape, ndim)?;

    let total_a = total_elements(outer_size_a)?;
    if input.len() < total_a {
        return Err(Error::BufferSizeMismatch {
            expected: total_a,
            actual: input.len(),
        });
    }
    let total_b = total_elements(outer_size_b)?;
    if output.len() < total_b {
        return Err(Error::BufferSizeMismatch {
            expected: total_b,
            actual: output.len(),
        });
    }

    let Some(dims) = hptt_dims(perm, shape, Some((outer_size_a, outer_size_b)), num_threads)?
    else {
        return Ok(());
    };

    // SAFETY: every array in `dims` has `dims.dim` elements, and both buffers were
    // checked above to hold the elements that the sizes describe.
    unsafe {
        ffi::zTensorTranspose(
            dims.perm.as_ptr(),
            dims.dim,
            alpha,
            conj,
            input.as_ptr(),
            dims.shape.as_ptr(),
            optional_ptr(&dims.outer_a),
            beta,
            output.as_mut_ptr(),
            optional_ptr(&dims.outer_b),
            dims.num_threads,
            order.to_hptt_flag(),
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// One interface to the eight public functions. Real types ignore `im` and `conj`.
    trait Element: Copy + PartialEq + std::fmt::Debug {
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
            let call = |perm, shape, outer| Call {
                perm,
                shape,
                outer,
                alpha: T::new(2.0, 0.0),
                beta: T::new(5.0, 0.0),
                num_threads: 1,
                conj: false,
                order: MemoryOrder::RowMajor,
            };
            for (perm, shape) in [
                (&[0][..], &[0][..]),
                (&[1, 0], &[0, 3]),
                (&[1, 0], &[3, 0]),
                (&[2, 0, 1], &[2, 0, 3]),
            ] {
                assert_eq!(T::transpose(&call(perm, shape, None), &[], &mut []), Ok(()));
            }

            let input = [T::new(3.0, 0.0); 20];
            let mut output = [T::new(7.0, 0.0); 8];
            let sub = call(&[1, 0], &[0, 3], Some((&[4, 5], &[4, 2])));
            assert_eq!(T::transpose(&sub, &input, &mut output), Ok(()));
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
                let call = Call {
                    perm: &[],
                    shape: &[],
                    outer,
                    alpha: T::new(2.0, 0.0),
                    beta: T::new(0.0, 0.0),
                    num_threads: 1,
                    conj: false,
                    order: MemoryOrder::RowMajor,
                };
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
            (input_len, output_len): (usize, usize),
            expected: Error,
        ) {
            let call = Call {
                perm,
                shape,
                outer,
                alpha: 1.0,
                beta: 0.0,
                num_threads,
                conj: false,
                order: MemoryOrder::RowMajor,
            };
            let result = f64::transpose(&call, &vec![1.0; input_len], &mut vec![0.0; output_len]);
            assert_eq!(result, Err(expected));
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
    fn padded_sub_tensor_uses_both_outer_sizes() {
        fn check<T: Element>() {
            let at = |x: f32| T::new(x, 0.0);
            // [[1, 2, 3], [4, 5, 6]] inside a 4x5 allocation; 9 marks the padding
            let mut input = [at(9.0); 20];
            for (row, values) in [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]].iter().enumerate() {
                for (col, &x) in values.iter().enumerate() {
                    input[row * 5 + col] = at(x);
                }
            }
            let mut output = [at(-1.0); 20];
            let call = Call {
                perm: &[1, 0],
                shape: &[2, 3],
                outer: Some((&[4, 5], &[5, 4])),
                alpha: at(1.0),
                beta: at(0.0),
                num_threads: 1,
                conj: false,
                order: MemoryOrder::RowMajor,
            };
            assert_eq!(T::transpose(&call, &input, &mut output), Ok(()));

            // [[1, 4], [2, 5], [3, 6]] inside a 5x4 allocation
            let mut expected = [at(-1.0); 20];
            for (row, values) in [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]].iter().enumerate() {
                for (col, &x) in values.iter().enumerate() {
                    expected[row * 4 + col] = at(x);
                }
            }
            assert_eq!(output, expected);
        }
        for_each_element!(check);
    }
}
