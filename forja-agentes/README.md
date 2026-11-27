# Forja Agentes

> Empresa de agentes IA que vende **agentes a medida para negocios** y **productos digitales**, con un humano aprobando todo gasto, publicación y contacto externo.

Es un paquete [Agent Company](https://agentcompanies.io) (`agentcompanies/v1`) para [Paperclip](https://github.com/paperclipai/paperclip), con el mismo formato que las plantillas de [paperclipai/companies](https://github.com/paperclipai/companies).

## Organigrama

```mermaid
graph TD
  CEO --> CTO & CPO & CMO & COO
  CTO --> SA[solutions-architect] & AB[agent-builder] & QA[agent-qa]
  CPO --> MR[market-researcher] & PC[product-creator]
  CMO --> CM[content-marketer] & SO[sales-outbound]
  COO --> CS[customer-success]
```

## Contenido

| Elemento | Cantidad |
|----------|----------|
| Agentes | 13 |
| Equipos | 4 (`agentes-ia`, `productos-digitales`, `crecimiento`, `operaciones`) |
| Skills | 9 |
| Catálogo inicial | 5 candidatos sin validar en `catalogo/candidatos.md` |

### Agentes

| Agente | Rol | Reporta a |
|--------|-----|-----------|
| `ceo` | Prioriza máximo 3 apuestas activas | — |
| `cto` | Dirige la línea de agentes | ceo |
| `solutions-architect` | Descubrimiento y especificación | cto |
| `agent-builder` | Construye los agentes | cto |
| `agent-qa` | Evaluación independiente | cto |
| `cpo` | Dirige el catálogo digital | ceo |
| `market-researcher` | Valida nichos antes de producir | cpo |
| `product-creator` | Produce plantillas, prompts, skills, paquetes | cpo |
| `cmo` | Embudo y mensaje | ceo |
| `content-marketer` | Fichas, artículos, publicaciones (borradores) | cmo |
| `sales-outbound` | Prospección legítima (borradores) | cmo |
| `coo` | Márgenes, cumplimiento, procesos | ceo |
| `customer-success` | Onboarding, soporte, renovaciones | coo |

### Skills

`aprobacion-humana`, `descubrimiento-cliente`, `especificacion-agente`, `evaluacion-agente`, `validacion-nicho`, `lanzamiento-producto-digital`, `secuencia-outreach`, `precios-y-margenes`, `playbook-soporte`.

## Decisiones de diseño

- **El que construye no evalúa.** `agent-builder` y `agent-qa` son agentes distintos; el CTO no entrega sin informe aprobado.
- **Validar antes de producir.** El CPO exige `validacion-nicho` antes de crear un producto.
- **Embudo único.** El producto digital barato es la puerta de entrada; el servicio de agentes es el ingreso recurrente.
- **Humano en el circuito.** Dinero, publicación, comunicación saliente, contratos y datos personales requieren `aprobacion-humana`. Los agentes dejan **borradores**, nunca envían.
- **Márgenes mínimos explícitos** en `precios-y-margenes` (60 % productos, 50 % servicios), modificables por el CEO.

## Cómo importarla

Con el CLI de Paperclip (ver el repositorio de Paperclip para instalarlo):

```bash
paperclipai company import --from ./forja-agentes --dry-run
```

Si el `--dry-run` es correcto, repite el comando sin `--dry-run`.

## Antes de usarla en serio

- Los **presupuestos por agente** están en `.paperclip.yaml` (340 USD/mes en total, valores de arranque). Faltan las **herramientas reales** (CRM, correo, tienda de productos, pasarela de pago). Se configuran en Paperclip al importar, no en este paquete.
- Los contratos tipo, términos de uso y tratamiento de datos (RGPD) deben revisarlos un abogado y un asesor humanos.
- Los márgenes y umbrales son valores iniciales razonables, no datos de mercado: ajústalos con tus costes reales.
- Esta plantilla **no se ha probado con `paperclipai company import`** todavía.
