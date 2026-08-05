# Multimodal RAG Failure Atlas

A research-oriented project for studying failure modes in multimodal retrieval and retrieval-conditioned generation across images and video.

The project separates three sources of failure:

- representation failures in multimodal embedding spaces;
- retrieval-system failures introduced by approximate search;
- grounding failures when a generator receives retrieved visual evidence.

The work begins with exact image retrieval, progresses through ANN systems and failure analysis, and later extends to controlled generation experiments and video retrieval.

## Planning

- [Master research plan](docs/planning/multimodal_rag_failure_atlas_plan.md)
- [Library master list](docs/planning/library_master_list.md)
- [Phase 1  -  Image retrieval](docs/planning/phase1/image_retrieval_study.md)
- [Phase 2A - Indexing ablations](docs/planning/phase2/approximate_retrieval_systems.md)
- [Phase 2B - Hard-query failure benchmark](docs/planning/phase2/hard_query_failure_benchmark_plan.md)
- [Phase 3  -  Failure taxonomy and browser](docs/planning/phase3/failure_taxonomy_and_browser.md)
- [Phase 4  -  Retrieval-conditioned generation](docs/planning/phase4/retrieval_conditioned_generation.md)
- [Phase 5  -  Video retrieval](docs/planning/phase5/video_retrieval_extension.md)

## Status

Planning and experimental design. Implementation has not started.

## License

This project is licensed under the MIT License.
