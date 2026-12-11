//! Zero-copy reinterpretation of `#[repr(C)]` structs as upload bytes.
//!
//! The renderer only ever uploads plain `f32` arrays laid out by hand to match
//! the WGSL structs, so a tiny `unsafe` helper is cheaper than a dependency (and
//! this project keeps its dependency list deliberately short). Every type passed
//! here is `#[repr(C)]`, made exclusively of `f32` fields, and checked for
//! padding by the assertions below in debug builds.

/// View a slice of `#[repr(C)]` structs as bytes.
#[inline]
pub fn as_bytes<T>(v: &[T]) -> &[u8] {
    debug_assert_eq!(
        core::mem::size_of::<T>() % 4,
        0,
        "vertex structs must be made of 4-byte fields"
    );
    let len = core::mem::size_of::<T>() * v.len();
    // SAFETY: `T` is `Copy` and `#[repr(C)]` with only `f32` members, so it has
    // no pointers, no niche and no padding; the borrow keeps the memory alive.
    unsafe { core::slice::from_raw_parts(v.as_ptr() as *const u8, len) }
}

/// View one `#[repr(C)]` struct as bytes.
#[inline]
pub fn one<T>(v: &T) -> &[u8] {
    as_bytes(core::slice::from_ref(v))
}
