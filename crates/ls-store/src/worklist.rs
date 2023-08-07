use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use ls_types::{ErrorCode, LineScribeError, LsResult, PageDocument, WorklistStatus};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

/// Write bytes atomically using a unique temporary file in the target directory + fsync + rename.
pub fn write_atomic_bytes(target: &Path, bytes: &[u8]) -> LsResult<()> {
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_name = format!(
        ".{}.tmp.{}",
        target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("linescribe"),
        Uuid::new_v4()
    );
    let tmp_path = target.with_file_name(tmp_name);
    let res = (|| -> std::io::Result<()> {
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        fs::rename(&tmp_path, target)?;
        Ok(())
    })();
    if let Err(err) = res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
}

/// Safe RAII temporary directory that automatically cleans up on drop.
pub struct SafeTempDir {
    pub path: PathBuf,
}

impl SafeTempDir {
    pub fn new(prefix: &str) -> LsResult<Self> {
        let dir = std::env::temp_dir().join(format!("{prefix}-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir)?;
        Ok(Self { path: dir })
    }
}

impl Drop for SafeTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorklistItem {
    pub page_id: String,
    pub source_filename: String,
    pub input_sha256: String,
    pub status: WorklistStatus,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchWorklist {
    pub batch_id: String,
    pub items: Vec<WorklistItem>,
    pub interrupted: bool,
    pub created_at: String,
    pub updated_at: String,
}

pub struct WorkbenchStore {
    pub root_dir: PathBuf,
    conn: Connection,
}

impl WorkbenchStore {
    pub fn open(root_dir: &Path) -> LsResult<Self> {
        fs::create_dir_all(root_dir)?;
        fs::create_dir_all(root_dir.join("images"))?;
        let db_path = root_dir.join("workbench.db");
        let conn = Connection::open(&db_path).map_err(|e| LineScribeError::StorageCorruption {
            code: ErrorCode::StorageCorruption,
            message: format!("failed to open sqlite store {}: {e}", db_path.display()),
        })?;
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            CREATE TABLE IF NOT EXISTS pages (
                page_id TEXT PRIMARY KEY,
                input_sha256 TEXT NOT NULL,
                source_filename TEXT NOT NULL,
                status TEXT NOT NULL,
                doc_json TEXT NOT NULL,
                image_path TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_pages_sha ON pages(input_sha256);
            CREATE TABLE IF NOT EXISTS batches (
                batch_id TEXT PRIMARY KEY,
                batch_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            ",
        )
        .map_err(|e| LineScribeError::StorageCorruption {
            code: ErrorCode::StorageCorruption,
            message: format!("failed to initialize sqlite schema: {e}"),
        })?;

        Ok(Self {
            root_dir: root_dir.to_path_buf(),
            conn,
        })
    }

    pub fn find_by_sha256(&self, sha: &str) -> LsResult<Option<String>> {
        self.conn
            .query_row(
                "SELECT page_id FROM pages WHERE input_sha256 = ?1 LIMIT 1",
                params![sha],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| LineScribeError::StorageCorruption {
                code: ErrorCode::StorageCorruption,
                message: e.to_string(),
            })
    }

    pub fn save_page(
        &self,
        doc: &PageDocument,
        image_bytes: Option<&[u8]>,
        allow_duplicate: bool,
    ) -> LsResult<()> {
        if !allow_duplicate {
            if let Some(existing_id) = self.find_by_sha256(&doc.input_sha256)? {
                if existing_id != doc.page_id {
                    return Err(LineScribeError::DuplicateInput {
                        code: ErrorCode::DuplicateInput,
                        sha256: doc.input_sha256.clone(),
                        message: format!(
                            "image already imported under page_id '{existing_id}'"
                        ),
                    });
                }
            }
        }

        let img_rel = format!("images/{}.png", doc.page_id);
        let img_abs = self.root_dir.join(&img_rel);
        if let Some(bytes) = image_bytes {
            write_atomic_bytes(&img_abs, bytes)?;
        }

        let doc_json = serde_json::to_string(doc)?;
        let status_str = serde_json::to_string(&doc.status)?;
        self.conn
            .execute(
                "INSERT INTO pages (page_id, input_sha256, source_filename, status, doc_json, image_path, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                 ON CONFLICT(page_id) DO UPDATE SET
                   status = excluded.status,
                   doc_json = excluded.doc_json,
                   updated_at = excluded.updated_at",
                params![
                    doc.page_id,
                    doc.input_sha256,
                    doc.source_filename,
                    status_str,
                    doc_json,
                    img_rel,
                    doc.updated_at
                ],
            )
            .map_err(|e| LineScribeError::StorageCorruption {
                code: ErrorCode::StorageCorruption,
                message: format!("failed to persist page {}: {e}", doc.page_id),
            })?;
        Ok(())
    }

    pub fn load_page(&self, page_id: &str) -> LsResult<PageDocument> {
        let doc_json: String = self
            .conn
            .query_row(
                "SELECT doc_json FROM pages WHERE page_id = ?1",
                params![page_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| LineScribeError::StorageCorruption {
                code: ErrorCode::StorageCorruption,
                message: e.to_string(),
            })?
            .ok_or_else(|| {
                LineScribeError::invalid_input(format!("page_id '{page_id}' not found"))
            })?;
        let doc: PageDocument = serde_json::from_str(&doc_json)?;
        Ok(doc)
    }

    pub fn load_page_image_bytes(&self, page_id: &str) -> LsResult<Vec<u8>> {
        let img_rel: String = self
            .conn
            .query_row(
                "SELECT image_path FROM pages WHERE page_id = ?1",
                params![page_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| LineScribeError::StorageCorruption {
                code: ErrorCode::StorageCorruption,
                message: e.to_string(),
            })?
            .ok_or_else(|| {
                LineScribeError::invalid_input(format!("page_id '{page_id}' not found"))
            })?;
        Ok(fs::read(self.root_dir.join(img_rel))?)
    }

    pub fn list_pages(&self) -> LsResult<Vec<WorklistItem>> {
        let mut stmt = self
            .conn
            .prepare("SELECT page_id, source_filename, input_sha256, status, updated_at FROM pages ORDER BY updated_at DESC")
            .map_err(|e| LineScribeError::StorageCorruption {
                code: ErrorCode::StorageCorruption,
                message: e.to_string(),
            })?;
        let rows = stmt
            .query_map([], |r| {
                let st_json: String = r.get(3)?;
                let status: WorklistStatus =
                    serde_json::from_str(&st_json).unwrap_or(WorklistStatus::Pending);
                Ok(WorklistItem {
                    page_id: r.get(0)?,
                    source_filename: r.get(1)?,
                    input_sha256: r.get(2)?,
                    status,
                    updated_at: r.get(4)?,
                })
            })
            .map_err(|e| LineScribeError::StorageCorruption {
                code: ErrorCode::StorageCorruption,
                message: e.to_string(),
            })?;

        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| LineScribeError::StorageCorruption {
                code: ErrorCode::StorageCorruption,
                message: e.to_string(),
            })?);
        }
        Ok(out)
    }

    pub fn list_all_documents(&self) -> LsResult<Vec<PageDocument>> {
        let mut stmt = self
            .conn
            .prepare("SELECT doc_json FROM pages ORDER BY updated_at DESC")
            .map_err(|e| LineScribeError::StorageCorruption {
                code: ErrorCode::StorageCorruption,
                message: e.to_string(),
            })?;
        let rows = stmt
            .query_map([], |r| r.get::<_, String>(0))
            .map_err(|e| LineScribeError::StorageCorruption {
                code: ErrorCode::StorageCorruption,
                message: e.to_string(),
            })?;
        let mut out = Vec::new();
        for r in rows {
            let j = r.map_err(|e| LineScribeError::StorageCorruption {
                code: ErrorCode::StorageCorruption,
                message: e.to_string(),
            })?;
            out.push(serde_json::from_str(&j)?);
        }
        Ok(out)
    }

    pub fn save_batch(&self, batch: &BatchWorklist) -> LsResult<()> {
        let batch_json = serde_json::to_string(batch)?;
        self.conn
            .execute(
                "INSERT INTO batches (batch_id, batch_json, updated_at)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(batch_id) DO UPDATE SET batch_json = excluded.batch_json, updated_at = excluded.updated_at",
                params![batch.batch_id, batch_json, batch.updated_at],
            )
            .map_err(|e| LineScribeError::StorageCorruption {
                code: ErrorCode::StorageCorruption,
                message: e.to_string(),
            })?;
        Ok(())
    }

    pub fn load_batch(&self, batch_id: &str) -> LsResult<BatchWorklist> {
        let j: String = self
            .conn
            .query_row(
                "SELECT batch_json FROM batches WHERE batch_id = ?1",
                params![batch_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| LineScribeError::StorageCorruption {
                code: ErrorCode::StorageCorruption,
                message: e.to_string(),
            })?
            .ok_or_else(|| {
                LineScribeError::invalid_input(format!("batch_id '{batch_id}' not found"))
            })?;
        Ok(serde_json::from_str(&j)?)
    }
}
