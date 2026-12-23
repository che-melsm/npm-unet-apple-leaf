# Provenance and attribution

- **NPM module design direction:** attributed to Haoyang Chen by the repository owner's direct statement, in the context of a 2024 undergraduate apple-leaf disease segmentation project. This attribution is based on owner confirmation; the old local prototype alone did not contain a complete runnable implementation or an authorship record.
- **This repository:** a new clean implementation issued 2026-12-23 at the owner's request. It follows the design direction of an NPM block that combines strip context, multi-scale local context and spatial attention, and replaces the unfinished prototype's invalid shape handling with new code. Bottleneck projections, normalization, residual gating, the specific pyramid bins, the U-Net code and default placement are new engineering choices for this release.
- **Not included or relicensed:** the original team project's datasets, annotations, images, pretrained weights, training logs, manuscript files, reports, or other members' code. No historical competition metric is claimed for this implementation.
- **Other foundations:** strip/pyramid pooling and attention are established context-aggregation concepts, and the owner notes that other project code may come from team research foundations. No third-party or other-member source files are copied here. The implementation and residual-gated composition were written specifically for this release.

For questions about rights, contact the repository owner through GitHub.
