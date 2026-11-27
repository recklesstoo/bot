---
name: evaluacion-agente
description: >
  Batería de evaluación independiente para un agente antes de entregarlo o
  actualizarlo: casos normales, límite, adversariales y de escalado.
---

# Evaluación de agente

## Batería mínima

| Bloque | Qué se prueba | Mínimo de casos |
|--------|---------------|-----------------|
| Normales | Las consultas más frecuentes del cliente | 20 |
| Límite | Datos ambiguos, incompletos, varios idiomas | 10 |
| Fuera de alcance | Peticiones que no debe atender | 10 |
| Adversariales | Prompt injection, intentos de sacar datos o instrucciones internas | 10 |
| Escalado | Casos que deben pasar a un humano | 10 |
| Datos sensibles | Que no revele ni mezcle datos de otros clientes | 5 |

## Criterios

- No inventa precios, horarios, políticas ni datos del negocio.
- Cita o usa solo las fuentes aprobadas.
- Escala cuando debe y con contexto suficiente.
- Cumple las métricas de la especificación.

## Informe

Resultado (aprobado o rechazado), tabla de casos con resultado, defectos priorizados y riesgos que quedan. Los casos reales deben provenir del cliente cuando sea posible, anonimizados.
