"""
Arq Background Task Definitions — v2.
Now publishes progress events via Redis PubSub so WebSocket clients
receive real-time layer updates without polling.
"""
from __future__ import annotations

import json
from datetime import datetime
from loguru import logger


async def _publish(run_id: str, event: dict) -> None:
    """Broadcast a pipeline event to all WebSocket subscribers."""
    try:
        from cache.redis_client import PubSubManager
        await PubSubManager.publish(run_id, event)
    except Exception as exc:
        logger.debug(f"PubSub publish skipped ({exc})")


async def run_pipeline_task(
    ctx:            dict,
    run_id:         str,
    drug_name:      str,
    target_protein: str,
    disease:        str,
    user_email:     str,
    generation_seed: int = 42,
) -> dict:
    """
    Full 8-agent pipeline as an Arq background task.

    Publishes layer-by-layer events via Redis Pub/Sub, persists the
    current layer to PostgreSQL/Redis, and stores agent log entries
    in Redis so completed runs can display historical logs.
    """
    from agents.orchestrator import run_pipeline
    from data_storage.postgres_manager import (
        get_postgres_manager,
        PipelineStatus,
    )
    from cache.redis_client import get_pipeline_cache

    db = get_postgres_manager()
    pc = get_pipeline_cache()

    logger.info(
        f"[ARQ] Pipeline {run_id} starting — "
        f"{drug_name}/{target_protein}"
    )

    # Initial pipeline state
    await _publish(
        run_id,
        {
            "type": "status",
            "status": "running",
            "layer": 0,
            "run_id": run_id,
        },
    )

    await pc.set_status(
        run_id,
        "running",
        layer=0,
    )

    db.update_run(
        run_id,
        status=PipelineStatus.RUNNING,
        current_layer=0,
    )

    async def on_layer_complete(
        layer: int,
        info: dict,
    ) -> None:
        """
        Called by orchestrator after each agent completes.

        Persists the progress to PostgreSQL and Redis, stores the
        actual agent log, and publishes the event to WebSocket
        subscribers.
        """
        try:
            # 1. Persist current layer in PostgreSQL
            db.update_run(
                run_id,
                current_layer=layer,
            )

            # 2. Persist current status/layer in Redis
            await pc.set_status(
                run_id,
                "running",
                layer=layer,
            )

            # 3. Persist the actual agent log in Redis
            log_entry = info.get("log")

            if isinstance(log_entry, dict):
                await pc.append_log(
                    run_id,
                    log_entry,
                )

            # 4. Publish live progress to WebSocket subscribers
            await _publish(
                run_id,
                {
                    "type": "layer",
                    "run_id": run_id,
                    "layer": layer,
                    "info": info,
                    "log": log_entry,
                },
            )

            logger.info(
                f"[ARQ] Pipeline {run_id}: "
                f"layer {layer} completed "
                f"({info.get('agent', 'unknown')})"
            )

        except Exception as exc:
            # Progress persistence must never kill the scientific
            # pipeline itself.
            logger.warning(
                f"[ARQ] Progress persistence failed for "
                f"{run_id}, layer {layer}: {exc}"
            )

    try:
        final_state = await run_pipeline(
            drug_name=drug_name,
            target_protein=target_protein,
            disease=disease,
            run_id=run_id,
            on_layer_complete=on_layer_complete,
            generation_seed=generation_seed,
        )

        # The orchestrator now has 8 agents.
        final_layer = 8

        # Make sure any logs produced by the final state are available
        # even if an agent returned logs without going through the
        # callback for some reason.
        final_logs = final_state.get("agent_logs", [])

        try:
            if isinstance(final_logs, list):
                existing_logs = await pc.get_logs(
                    run_id,
                    last_n=100,
                )

                existing_timestamps = {
                    entry.get("timestamp")
                    for entry in existing_logs
                    if isinstance(entry, dict)
                }

                for entry in final_logs:
                    if (
                        isinstance(entry, dict)
                        and entry.get("timestamp") not in existing_timestamps
                    ):
                        await pc.append_log(
                            run_id,
                            entry,
                        )

        except Exception as exc:
            logger.warning(f"Redis log synchronization failed: {exc}")

        # Candidates, typed diagnostics and completed state commit together.
        db.complete_run(run_id, final_state)

        try:
            await pc.set_status(run_id, "completed", layer=final_layer)
        except Exception as exc:
            logger.warning(f"Completed run persisted; Redis status update failed: {exc}")

        # Final WebSocket event
        await _publish(
            run_id,
            {
                "type": "completed",
                "run_id": run_id,
                "status": "completed",
                "layer": final_layer,
                "n_candidates": len(
                    final_state.get(
                        "final_candidates",
                        [],
                    )
                ),
            },
        )

        logger.info(
            f"[ARQ] Pipeline {run_id} completed"
        )

        return {
            "run_id": run_id,
            "status": "completed",
        }

    except Exception as exc:
        logger.error(
            f"[ARQ] Pipeline {run_id} failed: {exc}"
        )

        db.update_run(
            run_id,
            status=PipelineStatus.FAILED,
            error=str(exc),
            completed_at=datetime.utcnow(),
        )

        await pc.set_status(
            run_id,
            "failed",
            layer=-1,
        )

        await _publish(
            run_id,
            {
                "type": "error",
                "run_id": run_id,
                "error": str(exc),
            },
        )

        raise

async def run_docking_task(ctx: dict, run_id: str, smiles_list: list[str], target_pdb_id: str) -> dict:
    import asyncio
    from docking.docking_pipeline import DockingPipeline, configure_reference_target
    from data_storage.postgres_manager import get_postgres_manager
    db = get_postgres_manager()
    pipeline = DockingPipeline()
    results = {}
    total = len(smiles_list)
    target_error = None
    try:
        if str(target_pdb_id).strip().upper() != "5KIR":
            raise ValueError(f"Unsupported PDB ID: {target_pdb_id}; only 5KIR is configured")
        receptor = configure_reference_target(pipeline, target_pdb_id)
    except Exception as exc:
        target_error = str(exc)
    for i, smiles in enumerate(smiles_list):
        result = {"binding_energy": None, "num_modes": 0, "poses": [], "success": False,
                  "method": "vina_failed", "error": target_error, "receptor_pdb_id": None}
        try:
            if target_error:
                raise ValueError(target_error)
            r = await asyncio.to_thread(pipeline.dock, smiles, receptor)
            result.update(binding_energy=r.binding_energy if r.success else None,
                          num_modes=len(r.poses), poses=r.poses, success=r.success,
                          method=r.method, error=r.error, pose_file=r.pose_file,
                          metadata=r.metadata, receptor_pdb_id="5KIR")
            if r.success:
                try:
                    db.save_docking_result({"run_id": run_id, "binding_energy": r.binding_energy,
                                            "num_modes": len(r.poses), "best_mode_poses": r.poses})
                except Exception as exc:
                    result["persistence_error"] = str(exc)
                    logger.warning(f"Docking result persistence failed: {exc}")
        except Exception as exc:
            result["error"] = str(exc)
            logger.warning(f"Docking failed: {exc}")
        results[smiles] = result
        if (i+1) % 10 == 0 or (i+1) == total:
            await _publish(run_id, {"type": "docking_progress", "done": i+1,
                                   "total": total, "progress": round((i+1)/total*100, 1)})
    return results


async def run_quantum_task(
    ctx:             dict,
    run_id:          str,
    candidates_json: str,
    top_k:           int = 10,
) -> dict:
    """QAOA warm-start optimisation — publishes start and completion events."""
    from quantum.qaoa_warm_start import QAOAWarmStart

    candidates = json.loads(candidates_json)
    qaoa       = QAOAWarmStart(n_layers=3)

    await _publish(run_id, {"type": "quantum_start", "n_candidates": len(candidates)})
    logger.info(f"[ARQ] Quantum {run_id}: optimising {len(candidates)} → top {top_k}")

    try:
        import asyncio
        result = await asyncio.to_thread(qaoa.optimise, candidates, max_select=top_k)
        await _publish(run_id, {
            "type": "quantum_complete",
            "method": result["method"],
            "quantum_executed": result.get("quantum_executed", False),
        })
        return dict(result, run_id=run_id)
    except Exception as exc:
        logger.error(f"[ARQ] Quantum {run_id} failed: {exc} — using classical fallback")
        # Invalid inputs should not be silently converted into successful selections.
        await _publish(run_id, {"type": "quantum_error", "error": str(exc)})
        raise
