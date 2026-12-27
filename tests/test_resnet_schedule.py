import importlib.util

spec = importlib.util.spec_from_file_location("train_resnet", "scripts/23_train_resnet.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)


def _h(best_epoch, n, drop_at):
    return [{"epoch": e, "lr": 1e-3 if e < drop_at else 1e-4,
             "val_macro_auprc": 1.0 if e == best_epoch else 0.5} for e in range(1, n + 1)]


def test_final_schedule_uses_median_epoch_and_lower_median_lr():
    best, epochs, lrs = tr.final_schedule([_h(4, 14, 99), _h(9, 19, 8), _h(10, 20, 6), _h(12, 22, 99)])
    assert best == [4, 9, 10, 12]
    assert epochs == 10  # median 9.5 rounds up
    assert lrs == [1e-3] * 7 + [1e-4] * 3  # 2 of 4 runs dropped from epoch 8


def test_validation_fold_is_never_held_out():
    held = [f for s in tr.CFG["splits"] for f in s["held_out"]]
    assert sorted(held) == list(range(1, 9))
    assert all(s["validation"] not in s["held_out"] and s["validation"] in range(1, 9) for s in tr.CFG["splits"])
