//! What a backend's lookahead groups hold once on the device: each
//! weight, uploaded the first time a group asks for it by
//! name. The package's lookaheads read the same weights; each has its own
//! quantiser scales, which are not held here.

use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, DeviceRepr};

use crate::Res;

pub struct Held {
    stream: Arc<CudaStream>,
    held: HashMap<String, Box<dyn Any>>,
    bytes: u64,
}

impl Held {
    pub fn new(stream: Arc<CudaStream>) -> Self {
        Self {
            stream,
            held: HashMap::new(),
            bytes: 0,
        }
    }

    /// `key`'s array: uploaded from what `make` gives the first time it is
    /// asked for, the same buffer every time after.
    pub fn get<T: DeviceRepr + 'static>(
        &mut self,
        key: &str,
        make: impl FnOnce() -> Res<Vec<T>>,
    ) -> Res<Arc<CudaSlice<T>>> {
        if let Some(b) = self.held.get(key) {
            return b
                .downcast_ref::<Arc<CudaSlice<T>>>()
                .cloned()
                .ok_or_else(|| format!("{key} is held as another type").into());
        }
        let v = make()?;
        let b = Arc::new(self.stream.clone_htod(v.as_slice())?);
        self.bytes += std::mem::size_of_val(v.as_slice()) as u64;
        self.held.insert(key.to_owned(), Box::new(b.clone()));
        Ok(b)
    }

    /// The bytes held.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}
