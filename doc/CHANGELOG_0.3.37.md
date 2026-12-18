# Satellitic 0.3.37

- Added leaf-level provenance for inherited radio and antenna configuration.
- Exposed resolved radio values and their provenance in scenario configuration
  reports and analysis preflight output.
- Rejected explicit `null` in inherited radio settings; omission remains the
  inheritance mechanism.
- Expanded execution manifests with schema/version metadata, UTC timestamp,
  software/dependency versions, configuration hashes, trajectory/sidecar
  fingerprints, and resolved configuration provenance.
- Made study-result JSON serialization reject non-finite numeric values.
- Added regression tests for global/group/station/radio-system precedence,
  group-free configurations, null rejection and execution manifests.
