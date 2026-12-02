# Puente TradingView -> riesgo -> ejecución (solo PAPER)

Estado real: **simulado**. No hay conexión con ningún broker; el "broker" es `bridge/paper.py`.
Para operar con dinero real faltan, y no están hechos: adaptador de NinjaTrader/Tradovate, conciliación de
posiciones con el broker, calendario económico, latido de conexión y 30 sesiones de forward test.

## Cómo se prueba (en tu ordenador)
1. `export BRIDGE_SECRET='<una clave larga que solo tú conoces>'` (nunca en el código ni en el chat).
2. `python -m bridge.server` -> escucha en `127.0.0.1:8765`, ruta `POST /alert`.
3. Para recibir alertas de TradingView necesitas un túnel (ngrok, cloudflared) que apunte a ese puerto. TradingView solo envía webhooks a URL públicas.
4. Mensaje de la alerta de TradingView (JSON):
   `{"secret":"...","id":"{{ticker}}-{{timenow}}","symbol":"MNQ","side":"long","entry":{{close}},"stop":<precio>,"target":<precio>,"ts":{{timenow}},"strategy":"nombre"}`
   `ts` debe ser epoch en segundos (TradingView da `{{timenow}}` en ISO: hay que convertirlo o usar un pequeño script intermedio). Las alertas con más de 60 s se rechazan.

## Qué hace antes de aceptar una orden
modo = PAPER -> JSON y secreto válidos -> instrumento autorizado -> stop obligatorio y del lado correcto ->
alerta no repetida -> límites de riesgo (`fund/risk.py`) -> condiciones de seguridad verificadas -> tamaño en
contratos enteros (si da 0, se descarta) -> orden bracket simulada -> registro con hashes encadenados.

## Límites por defecto (prompt de misión)
$100 por operación, $300 de pérdida diaria, 3 operaciones al día, parada tras 2 pérdidas seguidas.
Con MNQ eso significa stops de como máximo ~45 puntos con 1 contrato (el stop de 55 puntos del coach no cabe).
