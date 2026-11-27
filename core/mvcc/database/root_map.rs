//! Versioned `table_id -> root_page` bindings, indexed in both directions.
//!
//! Every cursor open resolves a physical root page to its MVCC table id
//! ([`super::MvStore::try_get_table_id_from_root_page_at`]). Keyed only by table id, that is a
//! scan of every binding per open, which dominates CPU once a schema has a few hundred tables
//! and indexes. [`RootMap`] keeps a reverse index beside the forward map so the lookup visits
//! only the bindings that name the requested page.

use super::{MVTableId, RootEntry};
use crate::alloc::{ConcurrentAllocator, TryReserveError};
use crate::skiplist::comparator::BasicComparator;
use crate::skiplist::map::Entry;
use crate::skiplist::SkipMap;
use std::fmt;

/// The versioned root bindings of an [`super::MvStore`], with a reverse index by root page.
///
/// `by_root` holds `(root_page, table_id)` for every binding in `by_id` whose `root_page` is
/// `Some`. Readers consult `by_root` first and then re-check each candidate against `by_id`, so
/// the invariant they rely on is one-sided: at every instant a reader can observe, `by_root` is a
/// **superset** of the `Some` bindings in `by_id`. A missing pair would make a lookup miss a live
/// owner (a panic in the non-passive lookup); an extra pair is harmless because the re-check
/// discards it. The mutators below order their two writes to preserve that: a pair is added
/// before `by_id` names its page and removed only after `by_id` stops naming it.
///
/// Writes to one table id must be serialized by the caller. They happen in checkpoint publish,
/// recovery and DDL commit, and the read-modify-write helpers on `MvStore`
/// (`publish_rootpage_visible`, `retire_rootpage`) already rely on that.
pub struct RootMap<A: ConcurrentAllocator> {
    by_id: SkipMap<MVTableId, RootEntry, BasicComparator, A>,
    by_root: SkipMap<(u64, MVTableId), (), BasicComparator, A>,
}

/// A read-only view of one forward binding. The skiplist's own `Entry` can remove itself, which
/// would drop the binding without its reverse pair; this wrapper exposes only the key and value so
/// every removal goes through [`RootMap::remove`] or [`RootMap::clear`].
pub struct RootRef<'a, A: ConcurrentAllocator>(Entry<'a, MVTableId, RootEntry, BasicComparator, A>);

impl<'a, A: ConcurrentAllocator> RootRef<'a, A> {
    pub fn key(&self) -> &'a MVTableId {
        self.0.key()
    }

    pub fn value(&self) -> &'a RootEntry {
        self.0.value()
    }
}

impl<A: ConcurrentAllocator> fmt::Debug for RootMap<A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RootMap")
            .field("by_id", &self.by_id)
            .finish_non_exhaustive()
    }
}

impl<A: ConcurrentAllocator> RootMap<A> {
    pub fn new_in(alloc: A) -> Self {
        Self {
            by_id: SkipMap::new_in(alloc.clone()),
            by_root: SkipMap::new_in(alloc),
        }
    }

    pub fn get(&self, table_id: &MVTableId) -> Option<RootRef<'_, A>> {
        self.by_id.get(table_id).map(RootRef)
    }

    pub fn iter(&self) -> impl Iterator<Item = RootRef<'_, A>> + '_ {
        self.by_id.iter().map(RootRef)
    }

    /// Table ids that may bind `root_page`, in ascending id order. A superset of the true
    /// owners: callers must re-check each id's entry in [`Self::get`].
    pub fn owners_of(&self, root_page: u64) -> impl Iterator<Item = MVTableId> + '_ {
        self.by_root
            .range((root_page, MVTableId(i64::MIN))..=(root_page, MVTableId(-1)))
            .map(|entry| entry.key().1)
    }

    pub fn insert(&self, table_id: MVTableId, entry: RootEntry) {
        let old_root = self.by_id.get(&table_id).and_then(|e| e.value().root_page);
        if let Some(root_page) = entry.root_page {
            self.by_root.get_or_insert((root_page, table_id), ());
        }
        self.by_id.insert(table_id, entry);
        self.forget_old_root(table_id, old_root, entry.root_page);
    }

    pub fn try_insert(&self, table_id: MVTableId, entry: RootEntry) -> Result<(), TryReserveError> {
        let old_root = self.by_id.get(&table_id).and_then(|e| e.value().root_page);
        if let Some(root_page) = entry.root_page {
            self.by_root.try_get_or_insert((root_page, table_id), ())?;
        }
        if let Err(err) = self.by_id.try_insert(table_id, entry) {
            // Undo the pair added above unless the surviving forward entry still names it.
            if let Some(root_page) = entry.root_page {
                if old_root != Some(root_page) {
                    self.by_root.remove(&(root_page, table_id));
                }
            }
            return Err(err);
        }
        self.forget_old_root(table_id, old_root, entry.root_page);
        Ok(())
    }

    pub fn remove(&self, table_id: &MVTableId) {
        if let Some(removed) = self.by_id.remove(table_id) {
            if let Some(root_page) = removed.value().root_page {
                self.by_root.remove(&(root_page, *table_id));
            }
        }
    }

    /// Single-threaded use only (recovery rebuilds the map from the schema).
    pub fn clear(&self) {
        self.by_id.clear();
        self.by_root.clear();
    }

    fn forget_old_root(&self, table_id: MVTableId, old_root: Option<u64>, new_root: Option<u64>) {
        if let Some(old_root) = old_root {
            if new_root != Some(old_root) {
                self.by_root.remove(&(old_root, table_id));
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn reverse_pairs(&self) -> Vec<(u64, MVTableId)> {
        self.by_root.iter().map(|entry| *entry.key()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alloc::TursoAllocator;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use std::collections::BTreeMap;

    fn expected_pairs(model: &BTreeMap<MVTableId, RootEntry>) -> Vec<(u64, MVTableId)> {
        let mut pairs: Vec<_> = model
            .iter()
            .filter_map(|(id, e)| e.root_page.map(|root| (root, *id)))
            .collect();
        pairs.sort();
        pairs
    }

    /// Interleaved insert, re-root, retire, remove and clear against a `BTreeMap` model: after
    /// every operation the reverse index equals the `Some` bindings of the forward map exactly,
    /// and `owners_of` answers from it.
    #[test]
    fn root_map_reverse_index_matches_model() {
        for seed in 0..32u64 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let map = RootMap::new_in(TursoAllocator);
            let mut model: BTreeMap<MVTableId, RootEntry> = BTreeMap::new();
            for step in 0..2_000 {
                let id = MVTableId::new(-rng.random_range(1..=40i64));
                match rng.random_range(0..100u32) {
                    0..=44 => {
                        // Insert or re-root, sometimes to an uncheckpointed (None) root, and
                        // often onto a page another id already holds (reuse).
                        let root_page = if rng.random_bool(0.15) {
                            None
                        } else {
                            Some(rng.random_range(2..=30u64))
                        };
                        let entry = RootEntry {
                            root_page,
                            begin: rng.random_range(0..100u64),
                            end: u64::MAX,
                            materialized_at: super::super::WalPos::ORIGIN,
                        };
                        if rng.random_bool(0.5) {
                            map.insert(id, entry);
                        } else {
                            map.try_insert(id, entry).unwrap();
                        }
                        model.insert(id, entry);
                    }
                    45..=69 => {
                        // Retire: same page, closed lifetime.
                        if let Some(e) = model.get_mut(&id) {
                            e.end = rng.random_range(100..200u64);
                            map.insert(id, *e);
                        }
                    }
                    70..=97 => {
                        map.remove(&id);
                        model.remove(&id);
                    }
                    _ => {
                        map.clear();
                        model.clear();
                    }
                }
                assert_eq!(
                    map.reverse_pairs(),
                    expected_pairs(&model),
                    "seed {seed} step {step}"
                );
                let page = rng.random_range(2..=30u64);
                let owners: Vec<_> = map.owners_of(page).collect();
                let expected: Vec<_> = model
                    .iter()
                    .filter(|(_, e)| e.root_page == Some(page))
                    .map(|(id, _)| *id)
                    .collect();
                assert_eq!(owners, expected, "seed {seed} step {step} page {page}");
            }
        }
    }
}
