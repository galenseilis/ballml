//! Internal scoped-thread helpers used by the `parallel` feature.

/// Number of worker threads to use for parallel work, capped by `work_items`.
pub(crate) fn worker_count(work_items: usize) -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(work_items)
        .max(1)
}

/// Applies `f` to every item in `items` across scoped worker threads, returning
/// results in input order.
pub(crate) fn map<T, R, F>(items: &[T], f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync,
{
    let threads = worker_count(items.len());
    if threads <= 1 {
        return items.iter().map(&f).collect();
    }
    let chunk = items.len().div_ceil(threads);
    let mut results: Vec<Option<R>> = (0..items.len()).map(|_| None).collect();
    let f = &f;
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (chunk_index, output) in results.chunks_mut(chunk).enumerate() {
            let start = chunk_index * chunk;
            let slice = &items[start..start + output.len()];
            handles.push(scope.spawn(move || {
                for (slot, item) in output.iter_mut().zip(slice) {
                    *slot = Some(f(item));
                }
            }));
        }
        for handle in handles {
            handle.join().expect("worker panicked");
        }
    });
    results
        .into_iter()
        .map(|slot| slot.expect("every item was processed"))
        .collect()
}
