"""
Database module for AI-Powered Object Detection System.
Provides SQLite database initialization, schemas, and relational CRUD operations.
Tables:
  1. detection_history
  2. detection_details
  3. training_history
  4. model_evaluation
  5. generated_reports
"""

import sqlite3
import json
import datetime
import os
import uuid
from pathlib import Path
from typing import Optional, List, Dict, Any

DB_PATH = Path(os.getenv("DATABASE_PATH", "detection_system.db"))


def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)


def init_db() -> None:
    """Initialize SQLite tables with proper constraints and relationships."""
    conn = get_db_connection()
    cursor = conn.cursor()

    # 1. detection_history
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS detection_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT NOT NULL,
        media_type TEXT DEFAULT 'image',
        camera_source TEXT DEFAULT 'Upload / File',
        detection_date TEXT NOT NULL,
        detection_time TEXT NOT NULL,
        model_name TEXT NOT NULL,
        model_version TEXT DEFAULT 'custom',
        total_objects INTEGER DEFAULT 0,
        detected_classes TEXT DEFAULT '',
        avg_confidence REAL DEFAULT 0.0,
        inference_time_ms REAL DEFAULT 0.0,
        status TEXT DEFAULT 'SUCCESS',
        alert_status TEXT DEFAULT 'SAFE',
        annotated_path TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)
    for column, column_def in (
        ("camera_source", "TEXT DEFAULT 'Upload / File'"),
        ("alert_status", "TEXT DEFAULT 'SAFE'"),
    ):
        try:
            cursor.execute(f"ALTER TABLE detection_history ADD COLUMN {column} {column_def}")
        except sqlite3.OperationalError as exc:
            if "duplicate column name" not in str(exc).lower():
                raise

    # 2. detection_details (Foreign key to detection_history)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS detection_details (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        detection_id INTEGER NOT NULL,
        class_id INTEGER NOT NULL,
        class_name TEXT NOT NULL,
        confidence REAL NOT NULL,
        x1 REAL NOT NULL,
        y1 REAL NOT NULL,
        x2 REAL NOT NULL,
        y2 REAL NOT NULL,
        box_width REAL NOT NULL,
        box_height REAL NOT NULL,
        frame_index INTEGER,
        video_time_seconds REAL,
        FOREIGN KEY (detection_id) REFERENCES detection_history(id) ON DELETE CASCADE
    );
    """)
    for column, column_type in (
        ("frame_index", "INTEGER"),
        ("video_time_seconds", "REAL"),
    ):
        try:
            cursor.execute(f"ALTER TABLE detection_details ADD COLUMN {column} {column_type}")
        except sqlite3.OperationalError as exc:
            if "duplicate column name" not in str(exc).lower():
                raise

    # 3. training_history
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS training_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_name TEXT NOT NULL UNIQUE,
        model_type TEXT NOT NULL,
        dataset_name TEXT NOT NULL,
        epochs INTEGER NOT NULL,
        batch_size INTEGER NOT NULL,
        img_size INTEGER NOT NULL,
        status TEXT DEFAULT 'PENDING',
        current_epoch INTEGER DEFAULT 0,
        train_loss REAL DEFAULT 0.0,
        val_loss REAL DEFAULT 0.0,
        mAP50 REAL DEFAULT 0.0,
        mAP50_95 REAL DEFAULT 0.0,
        weights_path TEXT,
        started_at TEXT,
        completed_at TEXT,
        error_message TEXT
    );
    """)

    # 4. model_evaluation
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS model_evaluation (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        evaluation_date TEXT NOT NULL,
        model_name TEXT NOT NULL,
        dataset_tested TEXT NOT NULL,
        test_images_count INTEGER DEFAULT 0,
        precision REAL DEFAULT 0.0,
        recall REAL DEFAULT 0.0,
        f1_score REAL DEFAULT 0.0,
        map50 REAL DEFAULT 0.0,
        map50_95 REAL DEFAULT 0.0,
        avg_inference_time_ms REAL DEFAULT 0.0,
        confusion_matrix_json TEXT,
        notes TEXT
    );
    """)

    # 5. generated_reports
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS generated_reports (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        report_code TEXT UNIQUE NOT NULL,
        report_type TEXT NOT NULL,
        title TEXT NOT NULL,
        format TEXT NOT NULL,
        file_path TEXT NOT NULL,
        generated_at TEXT NOT NULL,
        file_size_kb REAL DEFAULT 0.0,
        parameters_json TEXT
    );
    """)

    # 6. security_alerts
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS security_alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        incident_code TEXT UNIQUE NOT NULL,
        incident_date TEXT NOT NULL,
        incident_time TEXT NOT NULL,
        camera_source TEXT DEFAULT 'Webcam 0',
        severity TEXT DEFAULT 'MEDIUM',
        description TEXT NOT NULL,
        snapshot_path TEXT,
        status TEXT DEFAULT 'NEW',
        review_notes TEXT DEFAULT '',
        acknowledged_at TEXT,
        resolved_at TEXT,
        detection_id INTEGER,
        detection_detail_id INTEGER,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    for column in ("detection_id", "detection_detail_id"):
        try:
            cursor.execute(f"ALTER TABLE security_alerts ADD COLUMN {column} INTEGER")
        except sqlite3.OperationalError as exc:
            if "duplicate column name" not in str(exc).lower():
                raise

    # 7. monitoring_sessions
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS monitoring_sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_code TEXT UNIQUE NOT NULL,
        start_time TEXT NOT NULL,
        end_time TEXT,
        duration_seconds INTEGER DEFAULT 0,
        camera_source TEXT DEFAULT 'Webcam 0',
        total_frames_analyzed INTEGER DEFAULT 0,
        incidents_flagged INTEGER DEFAULT 0,
        status TEXT DEFAULT 'ACTIVE',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # 8. system_health_events
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS system_health_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        event_type TEXT NOT NULL,
        component TEXT NOT NULL,
        status TEXT NOT NULL,
        message TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS camera_captures (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER,
        camera_source TEXT NOT NULL,
        capture_path TEXT NOT NULL,
        captured_at TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (session_id) REFERENCES monitoring_sessions(id)
    );
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS app_settings (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    """)

    conn.commit()

    conn.close()


# ── Detection History CRUD ─────────────────────────────────────────────────────

def insert_detection_record(
    filename: str,
    model_name: str,
    model_version: str,
    total_objects: int,
    detected_classes: List[str],
    avg_confidence: float,
    inference_time_ms: float,
    detections: List[Dict[str, Any]],
    media_type: str = "image",
    annotated_path: Optional[str] = None,
    camera_source: str = "Upload / File",
    alert_status: str = "SAFE",
) -> int:
    conn = get_db_connection()
    cursor = conn.cursor()
    now = _utc_now()
    d_date = now.strftime("%Y-%m-%d")
    d_time = now.strftime("%H:%M:%S")

    cursor.execute("""
    INSERT INTO detection_history (
        filename, media_type, camera_source, detection_date, detection_time,
        model_name, model_version, total_objects, detected_classes,
        avg_confidence, inference_time_ms, status, alert_status, annotated_path
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'SUCCESS', ?, ?)
    """, (
        filename, media_type, camera_source, d_date, d_time,
        model_name, model_version, total_objects,
        ", ".join(sorted(set(detected_classes))),
        round(avg_confidence, 4), round(inference_time_ms, 2),
        alert_status, annotated_path
    ))
    detection_id = cursor.lastrowid

    for det in detections:
        b = det.get("bbox", {})
        x1, y1, x2, y2 = b.get("x1", 0), b.get("y1", 0), b.get("x2", 0), b.get("y2", 0)
        bw = round(abs(x2 - x1), 1)
        bh = round(abs(y2 - y1), 1)
        cursor.execute("""
        INSERT INTO detection_details (
            detection_id, class_id, class_name, confidence,
            x1, y1, x2, y2, box_width, box_height, frame_index, video_time_seconds
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            detection_id, det.get("class_id", 0), det.get("class_name", "object"),
            round(det.get("confidence", 0.0), 4),
            x1, y1, x2, y2, bw, bh,
            det.get("frame_index"), det.get("video_time_seconds")
        ))

    conn.commit()
    conn.close()
    return detection_id


# Alias for backward-compatibility
insert_detection = insert_detection_record


def get_all_history(limit: int = 100, model: Optional[str] = None, search: Optional[str] = None, date: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()

    query = "SELECT * FROM detection_history WHERE 1=1"
    params = []

    if model:
        query += " AND model_name LIKE ?"
        params.append(f"%{model}%")
    if search:
        query += " AND (filename LIKE ? OR detected_classes LIKE ?)"
        params.extend([f"%{search}%", f"%{search}%"])
    if date:
        query += " AND detection_date = ?"
        params.append(date)

    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)

    cursor.execute(query, params)
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def get_detection_by_id(detection_id: int) -> Optional[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM detection_history WHERE id = ?", (detection_id,))
    main_row = cursor.fetchone()
    if not main_row:
        conn.close()
        return None

    data = dict(main_row)
    cursor.execute("SELECT * FROM detection_details WHERE detection_id = ?", (detection_id,))
    data["details"] = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return data


def delete_detection_by_id(detection_id: int) -> bool:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM detection_history WHERE id = ?", (detection_id,))
    affected = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return affected


def clear_all_history() -> int:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM detection_details")
    cursor.execute("DELETE FROM detection_history")
    count = cursor.rowcount
    conn.commit()
    conn.close()
    return count


# ── Statistics & Analytics ─────────────────────────────────────────────────────

def get_dashboard_stats() -> Dict[str, Any]:
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*), COALESCE(SUM(total_objects), 0), COALESCE(AVG(inference_time_ms), 0) FROM detection_history")
    total_scans, total_objects, avg_time = cursor.fetchone()

    cursor.execute("SELECT COUNT(*) FROM detection_history WHERE media_type = 'video'")
    total_videos = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM detection_history WHERE COALESCE(alert_status, 'SAFE') = 'WEAPON_DETECTED'")
    weapon_scan_count = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM security_alerts WHERE status IN ('NEW', 'ACKNOWLEDGED', 'RESOLVED')")
    total_confirmed_incidents = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM training_history")
    training_runs = cursor.fetchone()[0]

    # Daily activity for chart
    cursor.execute("""
    SELECT detection_date, COUNT(*), SUM(total_objects)
    FROM detection_history
    GROUP BY detection_date
    ORDER BY detection_date DESC LIMIT 7
    """)
    daily_rows = cursor.fetchall()
    daily_activity = [{"date": r[0], "scans": r[1], "objects": r[2]} for r in reversed(daily_rows)]

    # Class distribution
    cursor.execute("""
    SELECT class_name, COUNT(*) as cnt
    FROM detection_details
    GROUP BY class_name
    ORDER BY cnt DESC LIMIT 10
    """)
    class_dist = {r[0]: r[1] for r in cursor.fetchall()}

    # Model usage distribution
    cursor.execute("""
    SELECT model_name, COUNT(*) as cnt
    FROM detection_history
    GROUP BY model_name
    """)
    model_dist = {r[0]: r[1] for r in cursor.fetchall()}

    # Recent 5 detections
    cursor.execute("SELECT * FROM detection_history ORDER BY id DESC LIMIT 5")
    recent = [dict(r) for r in cursor.fetchall()]

    cursor.execute("SELECT id, incident_code, incident_date, incident_time, severity, status, description, camera_source FROM security_alerts ORDER BY id DESC LIMIT 5")
    recent_alerts = [dict(r) for r in cursor.fetchall()]

    conn.close()
    return {
        "total_scans": total_scans,
        "total_objects": total_objects,
        "total_videos": total_videos,
        "weapon_scan_count": weapon_scan_count,
        "total_confirmed_incidents": total_confirmed_incidents,
        "avg_inference_time_ms": round(avg_time or 0.0, 1),
        "total_training_runs": training_runs,
        "daily_activity": daily_activity,
        "class_distribution": class_dist,
        "model_distribution": model_dist,
        "recent_detections": recent,
        "recent_alerts": recent_alerts,
    }


# ==============================================================================
# Security Alerts Management
# ==============================================================================

def create_security_alert(
    description: str,
    severity: str = "MEDIUM",
    camera_source: str = "Webcam 0",
    snapshot_path: Optional[str] = None,
    review_notes: str = "",
    detection_id: Optional[int] = None,
    detection_detail_id: Optional[int] = None
) -> Dict[str, Any]:
    """Create a new human-reviewable security incident alert."""
    conn = get_db_connection()
    cursor = conn.cursor()
    now = _utc_now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    incident_code = f"INC-{now.strftime('%Y%m%d')}-{uuid.uuid4().hex[:8].upper()}"
    timestamp = now.isoformat()

    if detection_id is not None:
        record = cursor.execute(
            "SELECT id FROM detection_history WHERE id = ?",
            (detection_id,),
        ).fetchone()
        if not record:
            conn.close()
            raise ValueError("The selected detection record does not exist.")

    if detection_detail_id is not None:
        detail = cursor.execute(
            "SELECT detection_id FROM detection_details WHERE id = ?",
            (detection_detail_id,),
        ).fetchone()
        if not detail or (detection_id is not None and detail["detection_id"] != detection_id):
            conn.close()
            raise ValueError("The selected object detection does not belong to this detection record.")
        if detection_id is None:
            detection_id = detail["detection_id"]

    cursor.execute("""
    INSERT INTO security_alerts (
        incident_code, incident_date, incident_time, camera_source,
        severity, description, snapshot_path, status, review_notes, detection_id,
        detection_detail_id, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'NEW', ?, ?, ?, ?)
    """, (
        incident_code, date_str, time_str, camera_source,
        severity, description, snapshot_path, review_notes, detection_id,
        detection_detail_id, timestamp
    ))
    alert_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return get_security_alert_by_id(alert_id)


def get_security_alerts(status_filter: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
    """Retrieve security incident alerts with optional status filtering."""
    conn = get_db_connection()
    cursor = conn.cursor()
    if status_filter and status_filter.upper() != "ALL":
        cursor.execute(
            "SELECT * FROM security_alerts WHERE status = ? ORDER BY id DESC LIMIT ?",
            (status_filter.upper(), limit)
        )
    else:
        cursor.execute("SELECT * FROM security_alerts ORDER BY id DESC LIMIT ?", (limit,))
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return [_enrich_security_alert(row) for row in rows]


def get_security_alerts_for_detection(
    detection_id: int,
    detection_detail_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Return incident records linked to a history record or a specific object result."""
    conn = get_db_connection()
    cursor = conn.cursor()
    if detection_detail_id is None:
        cursor.execute(
            "SELECT * FROM security_alerts WHERE detection_id = ? ORDER BY id DESC",
            (detection_id,),
        )
    else:
        cursor.execute(
            """
            SELECT * FROM security_alerts
            WHERE detection_id = ? AND detection_detail_id = ?
            ORDER BY id DESC
            """,
            (detection_id, detection_detail_id),
        )
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return [_enrich_security_alert(row) for row in rows]


def get_security_alert_by_id(alert_id: int) -> Optional[Dict[str, Any]]:
    """Retrieve a single security incident alert by ID."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM security_alerts WHERE id = ?", (alert_id,))
    row = cursor.fetchone()
    conn.close()
    return _enrich_security_alert(dict(row)) if row else None


def _enrich_security_alert(alert: Dict[str, Any]) -> Dict[str, Any]:
    """Attach the selected model result to an incident without duplicating alerts."""
    detection_id = alert.get("detection_id")
    if detection_id is None:
        return alert

    record = get_detection_by_id(detection_id)
    if not record:
        return alert

    alert.update({
        "detection_filename": record.get("filename"),
        "detection_source": record.get("media_type"),
        "detection_model": record.get("model_name"),
        "detection_date": record.get("detection_date"),
        "detection_time": record.get("detection_time"),
    })
    details = record.get("details", [])
    detail_id = alert.get("detection_detail_id")
    selected = next((item for item in details if item["id"] == detail_id), None)
    if selected is None and details:
        selected = max(details, key=lambda item: item["confidence"])
    if selected:
        alert.update({
            "detection_detail_id": selected["id"],
            "detection_object": selected["class_name"],
            "detection_class_id": selected["class_id"],
            "detection_confidence": selected["confidence"],
            "detection_bbox": {
                "x1": selected["x1"],
                "y1": selected["y1"],
                "x2": selected["x2"],
                "y2": selected["y2"],
            },
        })
    return alert


def update_security_alert_status(
    alert_id: int,
    status: str,
    review_notes: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """Update alert review lifecycle: NEW -> ACKNOWLEDGED -> RESOLVED or DISMISSED."""
    conn = get_db_connection()
    cursor = conn.cursor()
    now_str = _utc_now().isoformat()

    alert = get_security_alert_by_id(alert_id)
    if not alert:
        conn.close()
        return None

    status_upper = status.upper()
    ack_at = alert.get("acknowledged_at")
    res_at = alert.get("resolved_at")

    if status_upper == "ACKNOWLEDGED" and not ack_at:
        ack_at = now_str
    elif status_upper in ("RESOLVED", "DISMISSED") and not res_at:
        res_at = now_str

    notes = review_notes if review_notes is not None else alert.get("review_notes", "")

    cursor.execute("""
    UPDATE security_alerts
    SET status = ?, review_notes = ?, acknowledged_at = ?, resolved_at = ?
    WHERE id = ?
    """, (status_upper, notes, ack_at, res_at, alert_id))
    conn.commit()
    conn.close()
    return get_security_alert_by_id(alert_id)


def delete_security_alert(alert_id: int) -> bool:
    """Delete a specific security incident alert by ID."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM security_alerts WHERE id = ?", (alert_id,))
    affected = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return affected


def get_detection_summary(
    limit: int = 100,
    status_filter: Optional[str] = None,
    weapon_type: Optional[str] = None,
    date_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Retrieve detailed detection summaries joined with incident audit status."""
    conn = get_db_connection()
    cursor = conn.cursor()
    query = """
    WITH detection_summary AS (
    SELECT 
        d.id as detail_id,
        h.id as detection_id,
        d.class_name as object_name,
        d.class_name as object_type,
        d.confidence,
        d.x1, d.y1, d.x2, d.y2,
        d.box_width, d.box_height,
        d.frame_index,
        d.video_time_seconds,
        h.detection_date,
        h.detection_time,
        h.media_type as detection_source,
        h.model_name as model,
        CASE 
            WHEN a.id IS NOT NULL AND a.status IN ('NEW', 'ACKNOWLEDGED') THEN 'Review Required'
            ELSE 'Safe'
        END as status,
        a.incident_code,
        a.status as alert_status,
        h.annotated_path
    FROM detection_details d
    JOIN detection_history h ON d.detection_id = h.id
    LEFT JOIN security_alerts a ON a.id = (
        SELECT id FROM security_alerts
        WHERE detection_id = h.id
          AND (detection_detail_id IS NULL OR detection_detail_id = d.id)
        ORDER BY id DESC LIMIT 1
    )
    )
    SELECT * FROM detection_summary
    WHERE (? IS NULL OR lower(status) = lower(?))
      AND (? IS NULL OR lower(object_name) = lower(?))
      AND (? IS NULL OR detection_date = ?)
    ORDER BY detail_id DESC LIMIT ?
    """
    filter_value = None if not status_filter or status_filter.upper() == "ALL" else status_filter
    weapon_value = None if not weapon_type or weapon_type.upper() == "ALL" else weapon_type.strip()
    date_value = None if not date_filter or not date_filter.strip() else date_filter.strip()
    cursor.execute(
        query,
        (filter_value, filter_value, weapon_value, weapon_value, date_value, date_value, limit),
    )
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    for row in rows:
        utc_datetime = datetime.datetime.strptime(
            f"{row['detection_date']} {row['detection_time']}",
            "%Y-%m-%d %H:%M:%S",
        ).replace(tzinfo=datetime.timezone.utc)
        local_datetime = utc_datetime.astimezone()
        row["detection_timestamp_utc"] = utc_datetime.isoformat(timespec="seconds")
        row["local_date"] = local_datetime.strftime("%Y-%m-%d")
        row["local_time"] = local_datetime.strftime("%H:%M:%S")
        row["timezone"] = local_datetime.tzname() or "Local"
    return rows


# ==============================================================================
# Monitoring Sessions Management
# ==============================================================================

def start_monitoring_session(camera_source: str = "Webcam 0") -> Dict[str, Any]:
    """Start and persist a live monitoring session."""
    conn = get_db_connection()
    cursor = conn.cursor()
    now = _utc_now()
    session_code = f"SESS-{now.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
    start_str = now.isoformat()

    cursor.execute("""
    INSERT INTO monitoring_sessions (
        session_code, start_time, camera_source, status, created_at
    ) VALUES (?, ?, ?, 'ACTIVE', ?)
    """, (session_code, start_str, camera_source, start_str))
    session_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return {
        "id": session_id,
        "session_code": session_code,
        "start_time": start_str,
        "camera_source": camera_source,
        "status": "ACTIVE"
    }


def end_monitoring_session(
    session_id: int,
    total_frames: int = 0,
    incidents: int = 0
) -> Optional[Dict[str, Any]]:
    """Close an active monitoring session and compute duration."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT start_time FROM monitoring_sessions WHERE id = ?", (session_id,))
    row = cursor.fetchone()
    if not row:
        conn.close()
        return None

    start_dt = datetime.datetime.fromisoformat(row[0])
    if start_dt.tzinfo is None:
        start_dt = start_dt.astimezone()
    now = _utc_now()
    duration = max(0, int((now - start_dt.astimezone(datetime.timezone.utc)).total_seconds()))
    end_str = now.isoformat()

    cursor.execute("""
    UPDATE monitoring_sessions
    SET end_time = ?, duration_seconds = ?, total_frames_analyzed = ?,
        incidents_flagged = ?, status = 'COMPLETED'
    WHERE id = ?
    """, (end_str, duration, total_frames, incidents, session_id))
    conn.commit()
    conn.close()

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM monitoring_sessions WHERE id = ?", (session_id,))
    updated = cursor.fetchone()
    conn.close()
    return dict(updated) if updated else None


def get_latest_monitoring_session() -> Optional[Dict[str, Any]]:
    """Retrieve the most recent monitoring session."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM monitoring_sessions ORDER BY id DESC LIMIT 1")
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def get_monitoring_sessions(limit: int = 50) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM monitoring_sessions ORDER BY id DESC LIMIT ?",
        (limit,),
    )
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def get_monitoring_session_by_id(session_id: int) -> Optional[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM monitoring_sessions WHERE id = ?", (session_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def insert_camera_capture(
    session_id: Optional[int],
    camera_source: str,
    capture_path: str,
) -> int:
    conn = get_db_connection()
    cursor = conn.cursor()
    captured_at = _utc_now().isoformat()
    cursor.execute(
        """
        INSERT INTO camera_captures (session_id, camera_source, capture_path, captured_at)
        VALUES (?, ?, ?, ?)
        """,
        (session_id, camera_source, capture_path, captured_at),
    )
    capture_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return capture_id


def get_camera_captures(limit: int = 50) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM camera_captures ORDER BY id DESC LIMIT ?",
        (limit,),
    )
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


# ==============================================================================
# System Health & Diagnostic Events
# ==============================================================================

def log_health_event(event_type: str, component: str, status: str, message: str) -> None:
    """Log an operational diagnostic or health event."""
    conn = get_db_connection()
    cursor = conn.cursor()
    now_str = _utc_now().isoformat()
    cursor.execute("""
    INSERT INTO system_health_events (event_type, component, status, message, timestamp)
    VALUES (?, ?, ?, ?, ?)
    """, (event_type, component, status.upper(), message, now_str))
    conn.commit()
    conn.close()


def get_health_events(limit: int = 20) -> List[Dict[str, Any]]:
    """Retrieve recent operational health and diagnostic logs."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM system_health_events ORDER BY id DESC LIMIT ?", (limit,))
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


DEFAULT_APP_SETTINGS: Dict[str, Any] = {
    "camera_index": 0,
    "camera_resolution": "640x480",
    "confidence_threshold": 0.35,
    "iou_threshold": 0.45,
    "frame_verification_threshold": 3,
    "active_model": "custom",
    "active_checkpoint": "runs/weapon_model/weights/best.pt",
    "alert_sound_enabled": True,
    "browser_notifications_enabled": True,
    "screenshot_storage_path": "processed_images",
    "video_storage_path": "processed_videos",
}


def get_app_settings() -> Dict[str, Any]:
    """Load persisted settings merged over safe system defaults."""
    merged = dict(DEFAULT_APP_SETTINGS)
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT key, value FROM app_settings")
    for row in cursor.fetchall():
        key = row["key"]
        if key not in merged:
            continue
        try:
            merged[key] = json.loads(row["value"])
        except (ValueError, TypeError):
            merged[key] = row["value"]
    conn.close()
    return merged


def save_app_settings(updates: Dict[str, Any]) -> Dict[str, Any]:
    """Persist validated settings values into SQLite."""
    current = get_app_settings()
    now_str = _utc_now().isoformat()
    conn = get_db_connection()
    cursor = conn.cursor()
    for key in DEFAULT_APP_SETTINGS:
        if key in updates and updates[key] is not None:
            current[key] = updates[key]
            cursor.execute(
                """
                INSERT INTO app_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, json.dumps(current[key]), now_str),
            )
    conn.commit()
    conn.close()
    return current


def reset_app_settings() -> Dict[str, Any]:
    """Reset persisted settings back to defaults."""
    conn = get_db_connection()
    conn.execute("DELETE FROM app_settings")
    conn.commit()
    conn.close()
    return dict(DEFAULT_APP_SETTINGS)
