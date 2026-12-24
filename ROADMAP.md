# Roadmap de Ejecución — EXP-01 — Ruido Inicial, Simetría y Entrenamiento desde Cero

> **Prioridad sugerida en la serie:** Media (base conceptual)  
> **Estado actual:** Cold Staging completado (`results/dry_run_report.json` presente). Pendiente de ejecución real en GPU (DGX Spark) y cierre de portafolio.  
> **Referencias:** [`STATUS.md`](STATUS.md) · [`spark-implementation-plan.md`](spark-implementation-plan.md)

## Checklist para salir de Cold Staging

- [ ] Sincronizar el repositorio y `requirements.lock` hacia el nodo DGX Spark.
- [ ] Ejecutar los experimentos A1/A2-High/A2-Low/A3 (aritmética char-level) y B1 (corpus español + BPE-4096) en GPU.
- [ ] Generar el reporte y las gráficas finales en `results/` (reemplazando o complementando el dry-run de Cold Staging).
- [ ] Actualizar `STATUS.md` y `README.md` con hallazgos reales y métricas medidas.
- [ ] Añadir archivo `LICENSE` en la raíz.
