output "service_uri" {
  description = "Deployed Cloud Run service URL"
  value       = google_cloud_run_v2_service.pantrychef_api.uri
}

output "artifact_registry_repo" {
  description = "Artifact Registry Docker repository ID"
  value       = google_artifact_registry_repository.pantrychef.id
}
