---
name: Forja Agentes
description: Empresa de agentes IA que vende (1) agentes IA a medida y por suscripción para negocios y (2) productos digitales — plantillas, prompts, skills y paquetes de agentes — con aprobación humana en todo gasto, publicación y contacto externo
slug: forja-agentes
schema: agentcompanies/v1
version: 0.1.0
license: MIT
authors:
  - name: recklesstoo
goals:
  - Vender y mantener agentes IA para pymes (atención al cliente, ventas, back-office) con un proceso repetible de descubrimiento, construcción, evaluación y entrega
  - Publicar productos digitales de bajo coste marginal (plantillas, prompts, skills, paquetes de agentes) validados antes de producirse
  - Usar los productos digitales como puerta de entrada y las soluciones de agentes como ingreso recurrente
  - Operar con un humano en el circuito para dinero, contratos, publicación y comunicación saliente
---

Forja Agentes tiene dos líneas de negocio que se alimentan entre sí:

| Línea | Qué se vende | Modelo de ingreso |
|-------|--------------|-------------------|
| **Agentes IA para negocios** | Agentes de atención al cliente, cualificación de leads, seguimiento de cobros, redacción y back-office, configurados para cada cliente | Setup único + suscripción mensual de mantenimiento |
| **Productos digitales** | Plantillas, bibliotecas de prompts, skills y paquetes de agentes listos para usar | Venta única o suscripción de catálogo |

## Cómo fluye el trabajo

1. **Investigación** (market-researcher) detecta nichos y problemas con demanda real.
2. **CEO** prioriza apuestas trimestrales y decide a qué línea va cada una.
3. **Línea Agentes**: solutions-architect hace el descubrimiento y la especificación → agent-builder construye → agent-qa evalúa → customer-success entrega y hace seguimiento.
4. **Línea Productos**: product-creator produce → cpo revisa calidad → content-marketer publica la ficha y el contenido.
5. **Crecimiento**: sales-outbound y content-marketer generan demanda; los compradores de productos pasan a ser leads de agentes.
6. **COO** controla precios, márgenes, costes de modelos y cumplimiento.

## Reglas de gobierno (no negociables)

Ningún agente puede, sin aprobación humana explícita registrada en la tarea:
- gastar dinero o superar el presupuesto asignado,
- enviar comunicaciones a terceros (email, DM, formularios),
- publicar productos, precios o contenido,
- firmar o aceptar contratos, o prometer plazos y resultados a un cliente,
- tratar datos personales de clientes fuera de lo acordado.

Ver la skill `aprobacion-humana`.
