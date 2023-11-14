use std::path::Path;

use ls_types::{ErrorCode, LineScribeError, LsResult};
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};

fn db_err(ctx: &str, e: rusqlite::Error) -> LineScribeError {
    LineScribeError::Io {
        code: ErrorCode::IoError,
        message: format!("{ctx}: {e}"),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MigrationStatus {
    pub schema_version: u32,
    pub migrations_applied: Vec<String>,
    pub integrity_check: String,
    pub page_count: i64,
}

/// Apply idempotent forward schema migrations and verify SQLite integrity on `db_path`.
pub fn apply_sqlite_migrations(db_path: &Path) -> LsResult<MigrationStatus> {
    if let Some(parent) = db_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut conn = Connection::open(db_path)
        .map_err(|e| db_err(&format!("open sqlite {}", db_path.display()), e))?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS ls_schema_migrations (
            version INTEGER PRIMARY KEY,
            description TEXT NOT NULL,
            applied_at TEXT NOT NULL DEFAULT (datetime('now'))
        );",
    )
    .map_err(|e| db_err("init schema table", e))?;

    let migrations: &[(u32, &str, &str)] = &[
        (
            1,
            "create worklist telemetry summary index",
            "CREATE TABLE IF NOT EXISTS worklist_runs (
                run_id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                total_pages INTEGER NOT NULL DEFAULT 0,
                completed_pages INTEGER NOT NULL DEFAULT 0
            );",
        ),
        (
            2,
            "create export digest tracking table",
            "CREATE TABLE IF NOT EXISTS export_digests (
                page_id TEXT NOT NULL,
                format TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                PRIMARY KEY (page_id, format)
            );",
        ),
        (
            3,
            "create active learning split exclusion ledger",
            "CREATE TABLE IF NOT EXISTS al_split_ledger (
                writer_id TEXT PRIMARY KEY,
                assigned_split TEXT NOT NULL,
                recorded_at TEXT NOT NULL DEFAULT (datetime('now'))
            );",
        ),
    ];

    let mut applied = Vec::new();
    for &(ver, desc, sql) in migrations {
        let already: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM ls_schema_migrations WHERE version = ?1",
                params![ver],
                |r| r.get(0),
            )
            .unwrap_or(0);
        if already == 0 {
            let tx = conn
                .transaction()
                .map_err(|e| db_err(&format!("begin migration v{ver}"), e))?;
            tx.execute_batch(sql)
                .map_err(|e| db_err(&format!("apply migration v{ver}"), e))?;
            tx.execute(
                "INSERT INTO ls_schema_migrations (version, description) VALUES (?1, ?2)",
                params![ver, desc],
            )
            .map_err(|e| db_err(&format!("record migration v{ver}"), e))?;
            tx.commit()
                .map_err(|e| db_err(&format!("commit migration v{ver}"), e))?;
            applied.push(format!("v{ver}:{desc}"));
        }
    }

    let current_ver: u32 = conn
        .query_row(
            "SELECT COALESCE(MAX(version), 0) FROM ls_schema_migrations",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);
    let integrity: String = conn
        .query_row("PRAGMA integrity_check", [], |r| r.get(0))
        .unwrap_or_else(|_| "unknown".into());
    let page_count: i64 = conn
        .query_row("PRAGMA page_count", [], |r| r.get(0))
        .unwrap_or(0);

    Ok(MigrationStatus {
        schema_version: current_ver,
        migrations_applied: applied,
        integrity_check: integrity,
        page_count,
    })
}
