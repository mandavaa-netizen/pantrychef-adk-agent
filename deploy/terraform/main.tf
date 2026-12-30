terraform {
  required_version = ">= 1.6.0"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

resource "google_artifact_registry_repository" "pantrychef" {
  location      = var.region
  repository_id = "pantrychef"
  description   = "Container images for PantryChef ADK Agent (synthetic demo)"
  format        = "DOCKER"
}

resource "google_service_account" "pantrychef_runner" {
  account_id   = "pantrychef-adk-runner"
  display_name = "PantryChef ADK Cloud Run Runtime SA"
}

resource "google_cloud_run_v2_service" "pantrychef_api" {
  name     = var.service_name
  location = var.region
  ingress  = "INGRESS_TRAFFIC_ALL"

  template {
    service_account = google_service_account.pantrychef_runner.email

    scaling {
      min_instance_count = 0
      max_instance_count = var.max_instances
    }

    containers {
      image = var.container_image

      ports {
        container_port = 8080
      }

      env {
        name  = "GOOGLE_GENAI_USE_VERTEXAI"
        value = "TRUE"
      }
      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }
      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.region
      }
      env {
        name  = "PANTRYCHEF_MODEL"
        value = var.model_name
      }
      env {
        name  = "PANTRYCHEF_OTEL_EXPORTER"
        value = "jsonl"
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "1Gi"
        }
      }

      startup_probe {
        http_get {
          path = "/healthz"
          port = 8080
        }
      }
    }
  }
}
