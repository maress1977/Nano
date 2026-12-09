# Zeetrex · Estructura organizacional y descripciones de puestos

> Copia en Markdown exportada del [Google Doc original](https://docs.google.com/document/d/1-3JxnpCRWEfbvP187TADD3R4IqVHZmfgVq6hyWQMMVo/edit) el 2026-12-09. Para editar, usá el original y volvé a exportar.

*Versión 1 · diciembre 2026 · borrador para validar con los fundadores*

## Resumen

**Zeetrex necesita pasar de una estructura de fundadores a una estructura de funciones, con un dueño claro para cada métrica que mira un inversor.** Este documento define 9 familias de puestos para las 26 personas identificadas hoy, quién reporta a quién, qué decide cada rol y qué KPI de la planilla financiera le pertenece. También marca los 8 puestos que faltan para sostener el crecimiento hacia una ronda de inversión.  
El formato sigue prácticas de empresas de software de referencia: familias de puestos con niveles (como el handbook público de GitLab), equipos pequeños y estables por dominio con un líder técnico (el modelo de squads de Spotify y los "two-pizza teams" de Amazon), y un único responsable por métrica (el "DRI" de Apple y GitLab).  
**Supuestos a validar.** Los cargos de Director General, Director de Finanzas y Director de Tecnología fueron asignados por nosotros, no definidos por los fundadores. Las líneas de reporte de los 14 desarrolladores y la organización en cuatro equipos por industria también son una propuesta. Todo lo marcado como **(supuesto)** debe confirmarse antes de comunicarse al equipo.

## Organigrama propuesto

| Nivel | Puesto | Persona | Reporta a |
| :---- | :---- | :---- | :---- |
| Directorio | Socio fundador, inversor y asesor legal | Sebastian Cordova Montoya Moyano | Directorio de socios |
| Dirección | Director General (supuesto) | Daniel Padin | Directorio de socios |
| Dirección | Director de Tecnología (supuesto) | Luciano Calcagno | Daniel Padin |
| Dirección | Director de Finanzas (supuesto) | Walter Luque | Daniel Padin |
| Dirección | Directora de Satisfacción al Cliente y Ventas | Florencia Schenone | Daniel Padin |
| Gerencia | Gerente de Desarrollo | Alejandro Ledesma | Luciano Calcagno |
| Consultoría | Consultor de tecnología | Pablo Duplessy, Eduardo Ettlin | Luciano Calcagno |
| Liderazgo técnico | Arquitecto y líder de software, equipo Logística (supuesto) | Sergio Grittini | Alejandro Ledesma |
| Liderazgo técnico | Arquitecto y líder de software, equipo Retail (supuesto) | Diego Lesserteseur | Alejandro Ledesma |
| Liderazgo técnico | Arquitecto y líder de software, equipo Alimentos (supuesto) | Fernando Maccione | Alejandro Ledesma |
| Liderazgo técnico | Arquitecto y líder de software, equipo Automotriz (supuesto) | Javier Bargas | Alejandro Ledesma |

### Equipos de desarrollo por industria (supuesto)

Proponemos cuatro equipos estables de 3 a 4 desarrolladores, uno por industria en la que trabaja Zeetrex, cada uno con un arquitecto como líder. La asignación es arbitraria y sirve como punto de partida; debería ajustarse según los clientes y proyectos en curso de cada persona.

| Equipo | Líder | Desarrolladores |
| :---- | :---- | :---- |
| Logística | Sergio Grittini | Santiago Matrero, Guillermo Cavallieri, Matias Ochoa, Joan Galvan |
| Retail | Diego Lesserteseur | Thomas Agustin, Patricio Mainero, Stefano Mugetti, Jazmin Nazarzadeh |
| Alimentos | Fernando Maccione | Agustin Barrero, Franco Juri, Franco Martinez |
| Automotriz | Javier Bargas | Magali Cristobo, Leandro Delgado, Juan Martin Terrizzi |

La web de Zeetrex informa 80 profesionales; quedan 54 personas por cargar en la planilla. Al sumarlas, cada una debería entrar en una de las familias de puestos de este documento o en uno de los puestos nuevos de la última sección.

## Cómo leer cada descripción

Cada puesto tiene los mismos bloques, para que se puedan comparar y usar en búsquedas, evaluaciones y en el data room de inversores:

> * **Propósito:** por qué existe el puesto, en una frase.  
> * **Responsabilidades:** lo que la persona hace de forma continua.  
> * **Decide sin consultar:** el alcance de su autoridad. Lo que no figura se escala a quien reporta.  
> * **KPIs que le pertenecen:** las métricas de la pestaña "KPIs y responsables" de las que es responsable único.  
> * **Perfil:** experiencia y competencias que se esperan.

## Dirección

### Director General (CEO)

**Persona:** Daniel Padin (cargo supuesto). **Reporta a:** directorio de socios. **Supervisa a:** Director de Tecnología, Director de Finanzas, Directora de Satisfacción al Cliente y Ventas.  
**Propósito:** fijar la estrategia de Zeetrex, asegurar el capital y el equipo para ejecutarla, y responder ante socios e inversores por el crecimiento.  
**Responsabilidades**

> * Definir la visión, el plan a tres años y los OKR de la compañía cada año y cada trimestre.  
> * Liderar la relación con inversores y la preparación de rondas: narrativa, data room, negociación de términos junto al Director de Finanzas y el asesor legal.  
> * Conducir el comité de dirección semanal y la revisión mensual de negocio con los KPIs de la planilla.  
> * Aprobar la estructura, las incorporaciones de gerentes y la política de compensación.  
> * Representar a Zeetrex ante los clientes estratégicos y en el mercado.

**Decide sin consultar:** prioridades trimestrales, contratación y salida de cualquier puesto de gerencia hacia abajo, gastos dentro del presupuesto aprobado, asignación de personas entre áreas.  
**KPIs que le pertenecen:** ARR, crecimiento de ingresos, Regla del 40\.  
**Perfil:** experiencia dirigiendo una empresa de servicios o software B2B, capacidad para vender la compañía a clientes e inversores, criterio para delegar en directores.

### Director de Tecnología (CTO)

**Persona:** Luciano Calcagno (cargo supuesto). **Reporta a:** Director General. **Supervisa a:** Gerente de Desarrollo y consultores de tecnología.  
**Propósito:** que lo que Zeetrex construye sea confiable, escalable y rentable, y que la tecnología sea una ventaja frente a la competencia.  
**Responsabilidades**

> * Definir la arquitectura de referencia, el stack y los estándares de calidad, seguridad y operación.  
> * Convertir lo que hoy se hace a medida en componentes y productos reutilizables que generen ingresos recurrentes.  
> * Planificar la capacidad del equipo técnico junto al Gerente de Desarrollo y a Ventas.  
> * Responder por la seguridad de la información y la continuidad de las 50 plataformas en producción.  
> * Acompañar la preventa técnica de las oportunidades grandes y la due diligence técnica de los inversores.

**Decide sin consultar:** decisiones de arquitectura y herramientas, proveedores de infraestructura dentro del presupuesto, prioridades del backlog técnico.  
**KPIs que le pertenecen:** margen bruto recurrente.  
**Perfil:** más de 10 años en ingeniería de software, experiencia liderando arquitecturas en producción para clientes empresariales, visión de producto.

### Director de Finanzas (CFO)

**Persona:** Walter Luque (cargo supuesto). **Reporta a:** Director General. **Supervisa a:** por ahora nadie; se propone sumar un Controller (ver puestos a cubrir).  
**Propósito:** que Zeetrex tenga números confiables, caja suficiente y la información que un inversor exige.  
**Responsabilidades**

> * Llevar el modelo financiero, el presupuesto anual y el forecast mensual de revenue, gross profit, EBITDA y caja.  
> * Cerrar el mes en tiempo y forma y presentar el reporte de gestión al comité de dirección.  
> * Medir la rentabilidad por cliente, proyecto y persona a partir del control de horas.  
> * Administrar la facturación, la cobranza y la política de precios junto a Ventas.  
> * Preparar el data room financiero y coordinar auditorías, impuestos y cumplimiento.

**Decide sin consultar:** pagos y cobranzas dentro del presupuesto, políticas contables, bancos e instrumentos de inversión de la caja.  
**KPIs que le pertenecen:** margen bruto, margen EBITDA, caja al cierre, burn multiple.  
**Perfil:** contador o economista con experiencia en empresas de servicios o software, manejo de métricas SaaS y de procesos de inversión.

### Directora de Satisfacción al Cliente y Ventas

**Persona:** Florencia Schenone. **Reporta a:** Director General. **Supervisa a:** por ahora nadie; se propone sumar ejecutivos de cuenta y Customer Success (ver puestos a cubrir).  
**Propósito:** conseguir clientes nuevos, que los actuales se queden y que compren más.  
**Responsabilidades**

> * Construir y llevar el pipeline comercial por industria, con etapas, probabilidades y forecast.  
> * Diseñar las propuestas y cerrar contratos junto a Tecnología (alcance) y Finanzas (precio).  
> * Medir la satisfacción (NPS o CSAT) y conducir revisiones de negocio trimestrales con los clientes principales.  
> * Detectar a tiempo el riesgo de baja y las oportunidades de expansión en cada cuenta.  
> * Generar casos de éxito y referencias para marketing e inversores.

**Decide sin consultar:** descuentos hasta el umbral que fije Finanzas, priorización de oportunidades, acciones de retención.  
**KPIs que le pertenecen:** clientes nuevos, churn anual de clientes, net revenue retention, CAC, LTV/CAC, payback del CAC.  
**Perfil:** experiencia en venta consultiva B2B de tecnología y en gestión de cuentas grandes en LATAM.

### Socio fundador, inversor y asesor legal

**Persona:** Sebastian Cordova Montoya Moyano. **Reporta a:** directorio de socios. **Supervisa a:** asesores legales externos.  
**Propósito:** proteger a la compañía y a sus socios, y dejarla lista legalmente para recibir inversión.  
**Responsabilidades**

> * Ordenar el estatuto, el pacto de socios y el libro de accionistas (cap table).  
> * Diseñar y revisar los contratos modelo con clientes, proveedores y empleados, incluida la propiedad intelectual del software.  
> * Preparar el plan de opciones para empleados (ESOP) y la estructura societaria que pide un inversor.  
> * Coordinar la due diligence legal de las rondas.

**Decide sin consultar:** criterios legales y redacción de contratos; la firma la realiza quien tenga el poder.  
**KPIs que le pertenecen:** ninguno de la planilla financiera. Su OKR mide la preparación legal para la ronda.

## Gerencia y liderazgo técnico

### Gerente de Desarrollo

**Persona:** Alejandro Ledesma. **Reporta a:** Director de Tecnología. **Supervisa a:** los cuatro arquitectos y líderes de software.  
**Propósito:** que los equipos entreguen a tiempo, con calidad y con el costo previsto.  
**Responsabilidades**

> * Asignar personas a equipos y proyectos y mantener el plan de capacidad.  
> * Implementar y controlar la carga de horas por persona, proyecto y cliente.  
> * Seguir el avance, el presupuesto y los riesgos de cada proyecto.  
> * Estandarizar las prácticas de entrega: integración continua, revisión de código, pruebas y despliegue.  
> * Controlar el costo de infraestructura y hosting de las plataformas.  
> * Liderar la búsqueda, el onboarding y la evaluación de desempeño del equipo técnico.

**Decide sin consultar:** asignación de personas a proyectos, calendario de entregas dentro de lo comprometido, contratación de desarrolladores dentro del presupuesto.  
**KPIs que le pertenecen:** costo de infraestructura. También mide utilización facturable y entregas a tiempo (indicadores operativos a agregar en la planilla).  
**Perfil:** experiencia gestionando más de 15 personas técnicas y varios proyectos en paralelo.

### Arquitecto y líder de software

**Personas:** Sergio Grittini, Diego Lesserteseur, Fernando Maccione, Javier Bargas. **Reporta a:** Gerente de Desarrollo. **Supervisa a:** los desarrolladores de su equipo (supuesto).  
**Propósito:** ser el responsable técnico de un dominio y de las personas que trabajan en él.  
**Responsabilidades**

> * Diseñar la solución técnica de los proyectos de su equipo y documentar las decisiones de arquitectura.  
> * Estimar alcance y esfuerzo en propuestas comerciales.  
> * Revisar código y cuidar la calidad, la seguridad y la deuda técnica.  
> * Hacer reuniones uno a uno con cada desarrollador y acompañar su plan de carrera.  
> * Identificar componentes que se puedan reutilizar entre clientes de la misma industria.

**Decide sin consultar:** diseño técnico dentro de los estándares, distribución de tareas en su equipo.  
**KPIs que le pertenecen:** ninguno de la planilla en forma directa; aporta a margen bruto recurrente y costo de infraestructura a través de la calidad y la reutilización.  
**Perfil:** más de 8 años desarrollando software, experiencia como líder técnico, conocimiento del negocio de su industria.

### Consultor de tecnología

**Personas:** Pablo Duplessy, Eduardo Ettlin. **Reporta a:** Director de Tecnología.  
**Propósito:** entender el problema del cliente y convertirlo en una propuesta que Zeetrex pueda construir y vender.  
**Responsabilidades**

> * Relevar procesos y necesidades del cliente y escribir el alcance funcional.  
> * Acompañar a Ventas en la preventa y en las demostraciones.  
> * Hacer de nexo entre el cliente y el equipo de desarrollo durante el proyecto.  
> * Detectar oportunidades de expansión en las cuentas en las que trabaja.

**Decide sin consultar:** la forma de relevar y documentar; los cambios de alcance se acuerdan con el líder técnico y Ventas.  
**KPIs que le pertenecen:** ninguno de la planilla en forma directa; aporta a clientes nuevos y net revenue retention.

### Desarrollador de software

**Personas:** los 14 desarrolladores listados en la planilla. **Reporta a:** el líder de su equipo (supuesto, ver tabla de equipos).  
**Propósito:** construir y mantener software que funcione en producción para los clientes de Zeetrex.  
**Responsabilidades**

> * Desarrollar funcionalidades con pruebas automatizadas y documentación mínima.  
> * Participar en la revisión de código de sus compañeros.  
> * Resolver incidentes de las plataformas de su equipo según la guardia acordada.  
> * Cargar sus horas cada día por proyecto y cliente.

**Niveles propuestos:** como Zeetrex informa un equipo senior, se proponen dos niveles, Senior y Senior II (referente técnico), con criterios explícitos de promoción: alcance de las tareas que resuelve sin ayuda, impacto en el equipo y en el cliente, y mentoría a otros.  
**Perfil:** más de 4 años de desarrollo profesional en el stack de Zeetrex.

## Puestos a cubrir para crecer

Una empresa que busca inversión necesita que las funciones de soporte no dependan de los fundadores. Estos son los puestos que proponemos sumar, en orden de prioridad:

| Prioridad | Puesto | Reporta a | Por qué |
| :---- | :---- | :---- | :---- |
| 1 | Controller / Analista financiero | Director de Finanzas | Cierre mensual, facturación y rentabilidad por cliente sin depender del director. |
| 1 | Gerente de Personas (People) | Director General | Búsquedas, evaluaciones, compensación y cultura para pasar de 80 a más de 150 personas. |
| 2 | Ejecutivo de cuentas (2) | Directora de Satisfacción al Cliente y Ventas | La meta de 30 clientes nuevos al año no se cubre con una sola persona vendiendo. |
| 2 | Customer Success Manager | Directora de Satisfacción al Cliente y Ventas | Bajar el churn al 5% y subir la retención neta por encima del 105%. |
| 2 | Product Manager | Director de Tecnología | Convertir soluciones a medida en productos con ingresos recurrentes. |
| 3 | Ingeniero de plataforma (SRE / DevOps) | Gerente de Desarrollo | Disponibilidad de las 50 plataformas y costo de infraestructura bajo control. |
| 3 | Líder de calidad (QA) | Gerente de Desarrollo | Estandarizar pruebas y bajar los incidentes en producción. |
| 3 | Marketing B2B | Directora de Satisfacción al Cliente y Ventas | Generar oportunidades y bajar el costo de adquisición. |

## Próximos pasos

> 1. Los fundadores confirman los cargos de dirección y las líneas de reporte marcadas como supuesto.  
> 2. Cada líder revisa la descripción de su puesto y la de su equipo en una reunión de 30 minutos.  
> 3. Se cargan las 54 personas restantes en la planilla, cada una con su familia de puesto.  
> 4. Se publican las descripciones en una carpeta compartida y se usan en búsquedas y evaluaciones desde el primer trimestre de 2027\.