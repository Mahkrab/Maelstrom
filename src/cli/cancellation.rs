//! Shared Ctrl-C flag setup for finite CLI operations.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

pub(super) fn install() -> Result<Arc<AtomicBool>, ctrlc::Error> {
    let flag = Arc::new(AtomicBool::new(false));
    let signal = Arc::clone(&flag);
    ctrlc::set_handler(move || signal.store(true, Ordering::Relaxed))?;
    Ok(flag)
}
