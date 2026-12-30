# Developer A synthetic dataset

## `java_app/`

A small, original order-management application (Spring Boot, Maven, JUnit 5, Mockito).
It is synthetic: all names, emails and values are invented, and there are no real
secrets, credentials or company data. Placeholders such as `${DB_URL}` and `changeme`
are intentional. Nothing here is built or run by BuildSage; the sources, `Dockerfile`
and `.github/workflows/ci.yml` are fixtures that Code-Aware RAG reads and chunks.

The base app is correct (no failure). Layout under `src/main/java/com/example/orders/`:
`controller/`, `service/`, `repository/`, `model/`, `config/`. Tests are under
`src/test/java/`, including `OrderServiceTest.createOrder_ShouldReturnOrder`.

## Planned scenarios (task 5.2)

Failures are added as patches against this base app in `datasets/dev_a/scenarios/`:

- `compilation_build`, `unit_test` (including the NullPointerException reference
  case in `OrderService.createOrder`), `missing_dependency` (for example removing
  `commons-lang3` from `pom.xml`), `docker_build`, `config_env` (for example a
  missing `DB_URL`): at least two each.
- Ambiguous, unsupported, insufficient-evidence, multiple-failed-jobs and
  prompt-injection-in-code-comment scenarios.

The structure is validated by task 5.5. Keep files small and stable, because the
code retrieval dataset (5.4) cites exact paths and line ranges.
