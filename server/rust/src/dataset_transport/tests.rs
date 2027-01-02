use super::*;
use axum::http::Response;
use serde_json::json;

fn object() -> WorkspaceObject {
    WorkspaceObject {
        workspace_id: Uuid::new_v4(),
        kind: ObjectKind::Dataset,
        sha256: hex::encode(Sha256::digest(b"abc")),
        bytes: 3,
    }
}

fn pin() -> ObjectVersion {
    ObjectVersion {
        workspace_key_version: 2,
        version_id: "immutable/2+=".into(),
    }
}

fn read_assignment() -> DatasetRead {
    DatasetRead {
        dataset_id: "ds_abc0123456789abc01234567".into(),
        snapshot_version: 12,
        part_id: 48,
    }
}

fn write_assignment() -> DatasetWrite {
    DatasetWrite {
        dataset_id: read_assignment().dataset_id,
        proposed_version: 13,
        intent_id: Uuid::new_v4(),
    }
}

fn transport(admit: Box<Admit>) -> DatasetTransport {
    DatasetTransport {
        client: Client::builder().no_proxy().build().unwrap(),
        admit,
    }
}

#[test]
fn transport_requires_private_trust_and_an_identity() {
    assert!(matches!(
        DatasetTransport::new(
            b"not a CA",
            b"no identity",
            Box::new(|_, _| panic!("unexpected admission"))
        ),
        Err(StoreError::Configuration)
    ));
}

#[tokio::test]
async fn invalid_bindings_fail_before_admission() {
    let service = transport(Box::new(|_, _| panic!("unexpected admission")));
    for data in [b"ab".to_vec(), b"abd".to_vec()] {
        assert!(matches!(
            service
                .put_dataset(&object(), write_assignment(), data)
                .await,
            Err(StoreError::InvalidPart)
        ));
    }
    for kind in [ObjectKind::Artifact, ObjectKind::Checkpoint] {
        let other = WorkspaceObject { kind, ..object() };
        assert!(matches!(
            service
                .put_dataset(&other, write_assignment(), b"abc".to_vec())
                .await,
            Err(StoreError::InvalidPart)
        ));
        assert!(matches!(
            service.get_dataset(&other, read_assignment(), &pin()).await,
            Err(StoreError::InvalidPart)
        ));
    }
    for bytes in [0, INLINE + 1] {
        let invalid = WorkspaceObject { bytes, ..object() };
        assert!(matches!(
            service
                .get_dataset(&invalid, read_assignment(), &pin())
                .await,
            Err(StoreError::InvalidPart)
        ));
    }
}

#[tokio::test]
async fn missing_or_invalid_assignment_fails_before_admission() {
    let service = transport(Box::new(|_, _| panic!("unexpected admission")));
    assert!(matches!(
        service.put(&object(), b"abc".to_vec()).await,
        Err(StoreError::InvalidPart)
    ));
    assert!(matches!(
        service.get(&object(), &pin()).await,
        Err(StoreError::InvalidPart)
    ));
    for read in [
        DatasetRead {
            dataset_id: "dataset-name".into(),
            ..read_assignment()
        },
        DatasetRead {
            snapshot_version: 0,
            ..read_assignment()
        },
        DatasetRead {
            part_id: -1,
            ..read_assignment()
        },
    ] {
        assert!(matches!(
            service.get_dataset(&object(), read, &pin()).await,
            Err(StoreError::InvalidPart)
        ));
    }
    for write in [
        DatasetWrite {
            dataset_id: "ds_".into(),
            ..write_assignment()
        },
        DatasetWrite {
            proposed_version: 0,
            ..write_assignment()
        },
        DatasetWrite {
            intent_id: Uuid::nil(),
            ..write_assignment()
        },
    ] {
        assert!(matches!(
            service.put_dataset(&object(), write, b"abc".to_vec()).await,
            Err(StoreError::InvalidPart)
        ));
    }
}

#[tokio::test]
async fn admission_checks_the_assignment_without_exposing_it_on_the_wire() {
    let dataset = object();
    for read in [false, true] {
        let mut expected = json!({"object":dataset});
        if read {
            expected["version"] = json!({"workspaceKeyVersion":2, "versionId":"immutable/2+="});
        }
        let write = write_assignment();
        let expected_write = write.clone();
        let service = transport(Box::new(move |target, ended| {
            assert!(!ended.is_cancelled());
            assert_eq!(serde_json::to_value(&target).unwrap(), expected);
            match target {
                DatasetTarget::Read { assignment, .. } => assert_eq!(assignment, read_assignment()),
                DatasetTarget::Write { assignment, .. } => assert_eq!(assignment, expected_write),
            }
            Box::pin(async { Err(StoreError::Conflict) })
        }));
        let result = if read {
            service
                .get_dataset(&dataset, read_assignment(), &pin())
                .await
                .map(drop)
        } else {
            service
                .put_dataset(&dataset, write, b"abc".to_vec())
                .await
                .map(drop)
        };
        assert!(matches!(result, Err(StoreError::Conflict)));
    }
}

#[tokio::test]
async fn dropping_a_transfer_ends_its_live_assignment_even_during_admission() {
    let (send, mut receive) = tokio::sync::mpsc::unbounded_channel();
    let service = transport(Box::new(move |_, ended| {
        send.send(ended).unwrap();
        Box::pin(std::future::pending())
    }));
    let object = object();
    let mut write = service.put_dataset(&object, write_assignment(), b"abc".to_vec());
    assert!(futures_util::poll!(&mut write).is_pending());
    let ended = receive.try_recv().unwrap();
    assert!(!ended.is_cancelled());
    drop(write);
    assert!(ended.is_cancelled());
}

#[tokio::test]
async fn read_requires_a_successful_response_of_exactly_the_pinned_length() {
    for status in [206, 302, 403, 503] {
        let response = Response::builder().status(status).body("abc").unwrap();
        assert!(matches!(
            receive(response.into(), 3, true).await,
            Err(StoreError::Unavailable)
        ));
    }
    for body in ["", "ab", "abcd"] {
        assert!(matches!(
            receive(Response::new(body).into(), 3, true).await,
            Err(StoreError::InvalidPart)
        ));
    }
    let unknown = reqwest::Body::wrap_stream(futures_util::stream::once(async {
        Ok::<_, std::io::Error>(b"abc".to_vec())
    }));
    assert!(matches!(
        receive(Response::new(unknown).into(), 3, true).await,
        Err(StoreError::InvalidPart)
    ));
    assert_eq!(
        receive(Response::new("abc").into(), 3, true).await.unwrap(),
        b"abc"
    );
}

#[tokio::test]
async fn write_receipts_are_bounded_and_use_the_grad_version_format() {
    for size in [0, 8193] {
        let response = Response::new(vec![b'x'; size]);
        assert!(matches!(
            receive(response.into(), 8192, false).await,
            Err(StoreError::InvalidPart)
        ));
    }
    let reply = Response::new(r#"{"workspaceKeyVersion":2,"versionId":"immutable/2+="}"#);
    let bytes = receive(reply.into(), 8192, false).await.unwrap();
    assert_eq!(
        serde_json::from_slice::<ObjectVersion>(&bytes).unwrap(),
        pin()
    );
}
