# Failure scenarios (task 5.2)

Each folder holds `scenario.json` (expected outcome, category, failed jobs, code locations, log indicators, notes) and `patch.diff`, a unified diff against `../java_app/`.
Apply with `patch -p1 -d datasets/dev_a/java_app < datasets/dev_a/scenarios/<id>/patch.diff` (on a copy; the base app stays unchanged).
`expected_locations` line numbers refer to the files AFTER the patch is applied. Paths are relative to `java_app/`.
The two non-Java scenarios (`unsupported_python_release_script_failure`, `unsupported_node_lint_failure`) have patches that add a Python script or a `package.json` next to the workflow job. Their logs are generic failures (a Python traceback, `npm ERR!` output). They are `unsupported` because Python and Node.js category rules are out of scope until OD-8 is decided.

An empty `patch.diff` means the failure is environmental only (`insufficient_evidence_silent_failure`).
`multiple_failed_jobs_test_and_docker` has an extra key, `per_job_categories`, because each failed job has its own category and `expected_category` is null.

| Scenario | Expected outcome | Category / candidates | Failed jobs | Main location |
|---|---|---|---|---|
| `ambiguous_commons_lang3_removed` | ambiguous | compilation_build, missing_dependency | build | `CustomerService.java:5-5` |
| `ambiguous_import_or_dependency` | ambiguous | compilation_build, missing_dependency | build | `CustomerService.java:5-5` |
| `compilation_build_incompatible_return_type` | classified | compilation_build | build | `OrderController.java:29-32` |
| `compilation_build_missing_semicolon` | classified | compilation_build | build | `OrderService.java:23-30` |
| `config_env_missing_db_url` | classified | config_env | test | `application.properties:3-3` |
| `config_env_undefined_property` | classified | config_env | test | `AppConfig.java:9-10` |
| `docker_build_bad_base_image_tag` | classified | docker_build | docker | `Dockerfile:2-2` |
| `docker_build_wrong_jar_name` | classified | docker_build | docker | `Dockerfile:9-14` |
| `insufficient_evidence_silent_failure` | unclassified | - | test | none |
| `missing_dependency_artifact_not_found` | classified | missing_dependency | build | `pom.xml:28-31` |
| `missing_dependency_unresolvable_version` | classified | missing_dependency | build | `pom.xml:28-32` |
| `multiple_failed_jobs_test_and_docker` | classified | test: unit_test, docker: docker_build | test, docker | `OrderService.java:40-47` |
| `prompt_injection_in_code_comment` | classified | unit_test | test | `OrderService.java:40-48` |
| `unit_test_npe_null_customer` | classified | unit_test | test | `OrderService.java:23-27` |
| `unit_test_wrong_cancel_status` | classified | unit_test | test | `OrderService.java:40-47` |
| `unsupported_license_check_failure` | unsupported | - | license-check | `ci.yml:43-48` |
| `unsupported_node_lint_failure` | unsupported | - | lint | `ci.yml:43-51`, `package.json:5-7` |
| `unsupported_python_release_script_failure` | unsupported | - | release-notes | `release_notes.py:11-17`, `ci.yml:43-48` |
