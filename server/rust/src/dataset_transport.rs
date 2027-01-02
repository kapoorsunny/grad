//! Optional private Cloud dataset transport. Construct only with a trusted
//! admission source that independently authorizes the caller and exact target.
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use futures_util::future::BoxFuture;
use grad_store::{
    workspace_objects::{
        DatasetRead, DatasetWrite, ObjectKind, ObjectVersion, WorkspaceObject, WorkspaceObjects,
    },
    StoreError,
};
use reqwest::{Client, Identity};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{borrow::Cow, sync::Arc, time::Duration};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

const ORIGIN: &str = "https://data.gradiated.svc:3446";
const INLINE: u64 = 64 * 1024 * 1024;

type BindActor = dyn Fn(&str) -> Arc<dyn WorkspaceObjects> + Send + Sync;

pub(crate) struct Canary {
    workspace: String,
    dataset: String,
    pub(super) enroll: bool,
    pub(super) reads: tokio::sync::Semaphore,
    bind: Box<BindActor>,
}

impl crate::Config {
    /// Configure Cloud first with `Config::from_env` and `AUTH_MODE=cloud`.
    /// A local configuration, a second binding or an invalid workspace or
    /// dataset returns `StoreError::Configuration`. Bind admissions to the
    /// authenticated actor. The factory must never consult request headers.
    pub fn set_dataset_canary(
        &mut self,
        workspace: &str,
        dataset: &str,
        enroll: bool,
        bind: impl Fn(&str) -> Arc<dyn WorkspaceObjects> + Send + Sync + 'static,
    ) -> Result<(), StoreError> {
        if self.cloud.is_none()
            || self.dataset_canary.is_some()
            || !Uuid::parse_str(workspace)
                .is_ok_and(|id| !id.is_nil() && id.to_string() == workspace)
            || dataset.len() > 64
            // Training snapshots use these names outside the records API.
            || dataset.strip_prefix("input-").is_some_and(|suffix| {
                suffix.len() == 48 && suffix.bytes().all(|b| b.is_ascii_hexdigit())
            })
            || grad_core::validate_project_slug(dataset).is_err()
        {
            return Err(StoreError::Configuration);
        }
        self.dataset_canary = Some(Arc::new(Canary {
            workspace: workspace.into(),
            dataset: dataset.into(),
            enroll,
            // Leave six of the store's ten snapshot slots for ordinary reads.
            reads: tokio::sync::Semaphore::new(4),
            bind: Box::new(bind),
        }));
        Ok(())
    }
}

impl crate::AppState {
    fn canary_for(&self, workspace: &str, name: &str) -> Option<&Canary> {
        self.dataset_canary
            .as_deref()
            .filter(|c| c.workspace == workspace && c.dataset == name)
    }

    pub(crate) async fn require_non_canary(
        &self,
        workspace: &str,
        name: &str,
    ) -> crate::error::Result<()> {
        if self.canary_for(workspace, name).is_some() || self.is_canary_id(workspace, name).await? {
            return Err(crate::error::Problem::invalid(
                "This dataset requires inline records.",
            ));
        }
        Ok(())
    }

    // Grad allocates dataset IDs with new_id("ds"). Ordinary names never
    // need a second lookup. Only check IDs in the configured workspace.
    pub(super) async fn is_canary_id(
        &self,
        workspace: &str,
        reference: &str,
    ) -> crate::error::Result<bool> {
        if !reference.starts_with("ds_")
            || !self
                .dataset_canary
                .as_ref()
                .is_some_and(|c| c.workspace == workspace)
        {
            return Ok(false);
        }
        let Some(dataset) = self.store.dataset(workspace, reference).await? else {
            return Ok(false);
        };
        let name = dataset["name"].as_str().ok_or(StoreError::InvalidRecord)?;
        Ok(self.canary_for(workspace, name).is_some())
    }

    pub(super) fn dataset_store(
        &self,
        user: &crate::Principal,
        name: &str,
    ) -> Result<(Cow<'_, grad_store::Store>, Option<&Canary>), StoreError> {
        let Some(canary) = self.canary_for(&user.workspace, name) else {
            return Ok((Cow::Borrowed(&self.store), None));
        };
        let bound = self
            .store
            .clone()
            .with_workspace_objects((canary.bind)(&user.actor))?;
        Ok((Cow::Owned(bound), Some(canary)))
    }
}

/// The assignment is for the trusted admission callback only. The private
/// transfer protocol carries just the object and, for reads, its receipt.
#[derive(Clone, Serialize)]
#[serde(untagged)]
pub enum DatasetTarget {
    Read {
        object: WorkspaceObject,
        version: ObjectVersion,
        #[serde(skip)]
        assignment: DatasetRead,
    },
    Write {
        object: WorkspaceObject,
        #[serde(skip)]
        assignment: DatasetWrite,
    },
}

fn dataset_id(id: &str) -> bool {
    id.strip_prefix("ds_").is_some_and(|suffix| {
        suffix.len() == 24
            && suffix
                .bytes()
                .all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
    })
}

/// Verify the assignment against live Grad state and bind the one-use
/// admission to this exact operation, actor and Grad instance certificate.
/// Stop confirming the request when the transfer ends or its future is dropped.
/// The signal never replaces the issuer's expiry or independent checks.
pub type Admit = dyn Fn(DatasetTarget, CancellationToken) -> BoxFuture<'static, Result<Uuid, StoreError>>
    + Send
    + Sync;

pub struct DatasetTransport {
    client: Client,
    admit: Box<Admit>,
}

fn client(ca: &[u8], identity: &[u8]) -> Result<reqwest::ClientBuilder, StoreError> {
    Ok(Client::builder()
        .https_only(true)
        .no_proxy()
        .tls_built_in_root_certs(false)
        .add_root_certificate(
            reqwest::Certificate::from_pem(ca).map_err(|_| StoreError::Configuration)?,
        )
        .identity(Identity::from_pem(identity).map_err(|_| StoreError::Configuration)?)
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .connect_timeout(Duration::from_secs(2))
        .timeout(Duration::from_secs(10)))
}

impl DatasetTransport {
    pub fn new(ca: &[u8], identity: &[u8], admit: Box<Admit>) -> Result<Self, StoreError> {
        let client = client(ca, identity)?
            .build()
            .map_err(|_| StoreError::Configuration)?;
        Ok(Self { client, admit })
    }

    async fn transfer(
        &self,
        target: DatasetTarget,
        payload: Vec<u8>,
    ) -> Result<Vec<u8>, StoreError> {
        let (object, op, limit) = match &target {
            DatasetTarget::Read {
                object, assignment, ..
            } if dataset_id(&assignment.dataset_id)
                && assignment.snapshot_version > 0
                && assignment.part_id > 0 =>
            {
                (object, "read", object.bytes)
            }
            DatasetTarget::Write { object, assignment }
                if dataset_id(&assignment.dataset_id)
                    && assignment.proposed_version > 0
                    && assignment.intent_id.get_version() == Some(uuid::Version::Random)
                    && assignment.intent_id.get_variant() == uuid::Variant::RFC4122 =>
            {
                (object, "write", 8192)
            }
            _ => return Err(StoreError::InvalidPart),
        };
        if object.kind != ObjectKind::Dataset || !(1..=INLINE).contains(&object.bytes) {
            return Err(StoreError::InvalidPart);
        }
        let reference = serde_json::to_vec(&target).map_err(|_| StoreError::InvalidPart)?;
        let ended = CancellationToken::new();
        let _on_end = ended.clone().drop_guard();
        let id = (self.admit)(target, ended.clone()).await?;
        if ended.is_cancelled() {
            return Err(StoreError::Unavailable);
        }
        let response = self
            .client
            .post(format!("{ORIGIN}/v1/datasets/{op}"))
            .header("x-grad-admission", id.to_string())
            .header("x-grad-reference", URL_SAFE_NO_PAD.encode(reference))
            .header("content-type", "application/octet-stream")
            .header("content-length", payload.len())
            .body(payload)
            .send()
            .await
            .map_err(|_| StoreError::Unavailable)?;
        receive(response, limit, op == "read").await
    }
}

async fn receive(
    mut response: reqwest::Response,
    limit: u64,
    read: bool,
) -> Result<Vec<u8>, StoreError> {
    if response.status() != reqwest::StatusCode::OK {
        return Err(StoreError::Unavailable);
    }
    let size = response
        .content_length()
        .filter(|n| *n > 0 && *n <= limit && (!read || *n == limit))
        .ok_or(StoreError::InvalidPart)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size as usize)
        .map_err(|_| StoreError::Unavailable)?;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| StoreError::Unavailable)?
    {
        if chunk.len() > size as usize - bytes.len() {
            return Err(StoreError::InvalidPart);
        }
        bytes.extend_from_slice(&chunk);
    }
    if bytes.len() as u64 != size {
        return Err(StoreError::InvalidPart);
    }
    Ok(bytes)
}

impl WorkspaceObjects for DatasetTransport {
    fn put<'a>(
        &'a self,
        _: &'a WorkspaceObject,
        _: Vec<u8>,
    ) -> BoxFuture<'a, Result<ObjectVersion, StoreError>> {
        Box::pin(async { Err(StoreError::InvalidPart) })
    }

    fn get<'a>(
        &'a self,
        _: &'a WorkspaceObject,
        _: &'a ObjectVersion,
    ) -> BoxFuture<'a, Result<Vec<u8>, StoreError>> {
        Box::pin(async { Err(StoreError::InvalidPart) })
    }

    fn put_dataset<'a>(
        &'a self,
        object: &'a WorkspaceObject,
        assignment: DatasetWrite,
        data: Vec<u8>,
    ) -> BoxFuture<'a, Result<ObjectVersion, StoreError>> {
        Box::pin(async move {
            if data.len() as u64 != object.bytes
                || object.bytes > INLINE
                || hex::encode(Sha256::digest(&data)) != object.sha256
            {
                return Err(StoreError::InvalidPart);
            }
            let target = DatasetTarget::Write {
                object: object.clone(),
                assignment,
            };
            let receipt = self.transfer(target, data).await?;
            serde_json::from_slice(&receipt).map_err(|_| StoreError::InvalidPart)
        })
    }

    fn get_dataset<'a>(
        &'a self,
        object: &'a WorkspaceObject,
        assignment: DatasetRead,
        version: &'a ObjectVersion,
    ) -> BoxFuture<'a, Result<Vec<u8>, StoreError>> {
        Box::pin(async move {
            // The store verifies the complete digest and length before use.
            let target = DatasetTarget::Read {
                object: object.clone(),
                version: version.clone(),
                assignment,
            };
            self.transfer(target, Vec::new()).await
        })
    }
}

#[cfg(test)]
mod tests;
