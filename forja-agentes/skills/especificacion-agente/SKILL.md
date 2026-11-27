---
name: especificacion-agente
description: >
  Plantilla de especificación de un agente para un cliente: alcance, límites,
  herramientas, escalado a humano, métricas y coste. Base para construir y evaluar.
---

# Especificación de agente

Un agente no se construye sin esta especificación aprobada por el CTO.

## Contenido obligatorio

1. **Objetivo** en una frase y a quién atiende.
2. **Alcance:** qué hace. **Fuera de alcance:** qué no hará nunca.
3. **Fuentes de conocimiento** y quién las mantiene al día.
4. **Herramientas y permisos**, con el mínimo imprescindible (solo lectura por defecto).
5. **Escalado a humano:** cuándo, a quién y con qué contexto.
6. **Tono y estilo** con ejemplos de respuestas buenas y malas.
7. **Datos personales:** cuáles, base legal, retención.
8. **Métricas de éxito** con umbral (por ejemplo, % resuelto sin humano, tasa de respuestas incorrectas).
9. **Coste por conversación estimado** y presupuesto mensual máximo.
10. **Plan de despliegue** por fases y plan de vuelta atrás.

## Criterio de calidad

Si agent-qa no puede convertir una frase de la especificación en un caso de prueba, la frase es demasiado vaga: reescríbela.
