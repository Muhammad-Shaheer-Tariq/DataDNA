"""Feature-wise empirical two-sample drift diagnostic for scored pairs."""

from datetime import UTC, datetime

from scipy.stats import ks_2samp


def drift(reference, current):
    if not reference or len(current) < 20:
        return dict(generated_at=None, status="not_available", drifted_features=0, total_features=0)
    keys = sorted(reference[0])
    changed = 0
    for key in keys:
        test = ks_2samp([r[key] for r in reference], [r[key] for r in current], method="asymp")
        changed += int(test.statistic > 0.2 and test.pvalue < 0.05 / len(keys))
    return dict(
        generated_at=datetime.now(UTC),
        status="drift_detected" if changed else "stable",
        drifted_features=changed,
        total_features=len(keys),
    )
