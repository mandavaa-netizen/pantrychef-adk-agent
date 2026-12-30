variable "project_id" {
  description = "Target Google Cloud project ID"
  type        = string
}

variable "region" {
  description = "Google Cloud region"
  type        = string
  default     = "us-central1"
}

variable "service_name" {
  description = "Cloud Run service name"
  type        = string
  default     = "pantrychef-adk-agent"
}

variable "container_image" {
  description = "Container image URI in Artifact Registry"
  type        = string
}

variable "model_name" {
  description = "Gemini model name"
  type        = string
  default     = "gemini-2.5-flash"
}

variable "max_instances" {
  description = "Maximum Cloud Run autoscaling instances"
  type        = number
  default     = 5
}
