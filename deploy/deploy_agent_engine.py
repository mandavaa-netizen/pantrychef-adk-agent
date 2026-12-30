"""Optional deployment script for Vertex AI Agent Engine.

Uses only environment variables — never hardcodes project IDs, buckets,
or credentials. Requires:
    pip install "google-cloud-aiplatform[adk,agent_engines]>=1.90.0"

Usage:
    GOOGLE_CLOUD_PROJECT=your-gcp-project-id \
    GOOGLE_CLOUD_LOCATION=us-central1 \
    STAGING_BUCKET=gs://your-staging-bucket \
    python deploy/deploy_agent_engine.py
"""

from __future__ import annotations

import os
import sys


def main() -> int:
    project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
    location = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    staging_bucket = os.getenv("STAGING_BUCKET")

    if not project_id or not staging_bucket:
        print(
            "Error: Set GOOGLE_CLOUD_PROJECT and STAGING_BUCKET environment variables "
            "before deploying to Vertex AI Agent Engine.",
            file=sys.stderr,
        )
        return 1

    import vertexai
    from vertexai import agent_engines
    from vertexai.preview.reasoning_engines import AdkApp

    from pantrychef_agent.agent import create_root_agent

    vertexai.init(project=project_id, location=location, staging_bucket=staging_bucket)

    adk_app = AdkApp(agent=create_root_agent(), enable_tracing=True)
    remote_agent = agent_engines.create(
        adk_app,
        display_name="pantrychef-adk-agent",
        description="Synthetic multi-agent meal planning and grocery concierge (ADK).",
        requirements=[
            "google-adk[a2a,db]>=2.17.0,<3.0.0",
            "pydantic>=2.10.0",
            "opentelemetry-sdk>=1.30.0",
        ],
    )
    print(f"Deployed Vertex AI Agent Engine resource: {remote_agent.resource_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
