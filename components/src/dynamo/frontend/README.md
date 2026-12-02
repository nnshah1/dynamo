<!-- # SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 -->

# Dynamo Frontend

The API gateway for serving LLM inference requests with OpenAI-compatible HTTP and KServe gRPC endpoints.

See [docs/components/frontend/](../../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/frontend/overview.md) for documentation.

## Count action replies against a deadline

Set `--action-deadline-ms` to count each reply to a robot-policy request as having
met or missed that deadline in `dynamo_frontend_request_deadline_total`. Robot
clients do not state one. It is measured, not enforced.
