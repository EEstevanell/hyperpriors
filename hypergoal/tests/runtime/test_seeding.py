from hypergoal.runtime.seeding import derive_seed


def test_derive_seed_is_stable_for_same_root_and_labels() -> None:
    seed1 = derive_seed(123, "evaluation", "worker")
    seed2 = derive_seed(123, "evaluation", "worker")

    assert seed1 == seed2


def test_derive_seed_distinguishes_runtime_roles() -> None:
    search_seed = derive_seed(123, "search")
    worker_seed = derive_seed(123, "evaluation", "worker")
    split_seed = derive_seed(123, "cv", "split")

    assert search_seed is not None
    assert worker_seed is not None
    assert split_seed is not None
    assert len({search_seed, worker_seed, split_seed}) == 3
