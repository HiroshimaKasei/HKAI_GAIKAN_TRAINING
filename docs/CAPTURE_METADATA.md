# Capture provenance and development evidence

Existing folder-only projects keep their existing deterministic image split. They
now warn that exact byte hashes do not establish independence of adjacent captures.

To enable grouped splitting, put a UTF-8 `capture_metadata.csv` at the root of each
configured image folder. It is copied with the folder and is not treated as an image.
Once any metadata file exists, every configured non-mask image needs exactly one row.
Paths are relative to the CSV folder; paths outside that folder are rejected.

```csv
path,production_lot_id,capture_session_id,group_id,camera_id,trigger_id,defect_type
frame001.png,lot-2026-10-A,session-A,,camera-1,trigger-001,
frame002.png,lot-2026-10-A,session-A,,camera-2,trigger-001,
```

Use globally unique lot/session/group identifiers. At least one of group_id,
capture_session_id or production_lot_id is required. Any shared identifier joins
captures into one split group, transitively, across cameras. Optional product_id,
trigger_id, timestamp and defect_type are preserved as provenance. Trigger IDs alone
are not a safe split key because frames within the same session remain correlated.

Groups cannot span explicitly configured training/calibration/final-test folders.
Where OK calibration or final-test folders are absent, whole groups are reserved
from OK training, deterministically by seed. At least one fitting group with two
images must remain, plus one group for each missing holdout. In metadata mode,
explicit NG final-test folders stay final-test-only; use NG Validation Folder for
NG calibration. No independent groups means a blocking error, not silent fallback.

Run dataset/calibration/final-test manifests retain capture metadata and bind it in
the manifest hash. launch_snapshot.json freezes it at launch. evidence_report.json
provides coverage, per-camera/per-defect counts and conditional zero-escape bounds.
Unknown cameras/defect types are explicitly NOT_RECORDED. A 0/10 escape result has a
conditional one-sided 95% upper bound near 25.9%, not proof of production reliability.
The bounds assume independent representative trials; software does not certify that
assumption. Group counts do not certify independence either.

DEVELOPMENT_PASS is a development policy outcome. It never grants production
qualification. Repeated threshold/model tuning against final-test results requires
new untouched final-test data before release qualification.
