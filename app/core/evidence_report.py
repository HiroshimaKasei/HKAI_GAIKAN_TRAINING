"""Evidence coverage and conditional uncertainty without factory qualification claims."""
from collections import defaultdict
from pathlib import Path
from app.core.quality_metrics import calculate_quality_metrics

def build_evidence_report(predictions, capture_metadata, quality_status):
    by_camera = defaultdict(list)
    by_defect = defaultdict(list)
    ng_groups = defaultdict(list)
    covered = 0
    for prediction in predictions:
        metadata = capture_metadata.get(str(Path(prediction.source_path).resolve()), {})
        if metadata:
            covered += 1
        by_camera[metadata.get('camera_id') or 'NOT_RECORDED'].append(prediction)
        if prediction.ground_truth_label == 'NG':
            by_defect[metadata.get('defect_type') or 'NOT_RECORDED'].append(prediction)
            if metadata.get('split_group'):
                ng_groups[metadata['split_group']].append(prediction)
    ng = [p for p in predictions if p.ground_truth_label == 'NG']
    escapes = sum(p.predicted_label == 'OK' for p in ng)
    zero_escape_upper = 1 - 0.05 ** (1 / len(ng)) if ng and escapes == 0 else None
    group_escapes = sum(any(p.predicted_label == 'OK' for p in values) for values in ng_groups.values())
    group_upper = 1 - 0.05 ** (1 / len(ng_groups)) if ng_groups and group_escapes == 0 else None
    return {
        'evidence_status': 'DEVELOPMENT_PASS' if quality_status == 'PASS' else 'EVALUATED',
        'production_qualified': False,
        'provenance_covered_images': covered,
        'total_images': len(predictions),
        'independence_verified': False,
        'warning': 'Development evidence only. Capture grouping cannot establish representative independent factory trials. Repeated tuning on this final test requires a new untouched test set.',
        'zero_escape_image_upper_95_if_independent': zero_escape_upper,
        'ng_capture_groups': len(ng_groups) if covered == len(predictions) else None,
        'zero_escape_group_upper_95_if_independent': group_upper,
        'interval_assumption': 'One-sided exact bound for zero escapes only; valid only for independent representative Bernoulli trials. Adjacent frames are not independent trials.',
        'per_camera': {key: calculate_quality_metrics(values).metrics for key, values in by_camera.items()},
        'per_defect': {key: calculate_quality_metrics(values).metrics for key, values in by_defect.items()},
    }
