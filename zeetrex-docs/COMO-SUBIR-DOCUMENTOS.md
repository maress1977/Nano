# Cómo subir documentos nuevos

Guía corta para que el repositorio se mantenga ordenado a medida que crece.

## 1. Elegí la sección

| Si el documento trata sobre… | Va en |
| :-- | :-- |
| Números, presupuesto, revenue, márgenes, caja, inversores | 01 Finanzas e inversores |
| Puestos, OKR, organigrama, sueldos, evaluaciones, onboarding | 02 Organización y personas |
| Horas, asignaciones, rentabilidad por cliente o proyecto | 03 Operación y control |
| Clientes, propuestas, contratos comerciales, NPS | 04 Clientes y comercial |
| Arquitectura, plataformas, seguridad, roadmap | 05 Producto y tecnología |
| Estatuto, socios, acciones, contratos modelo, propiedad intelectual | 06 Legal y societario |
| Un proceso paso a paso, o un agente o skill de Claude | 07 Agentes, skills y procesos |
| Definiciones o material de referencia externo | 08 Glosario y referencias |
| No sé | 00 Bandeja de entrada |

## 2. Nombrá el archivo

Formato: `Zeetrex · <Tema> · <detalle> · <AAAA-MM>`

Ejemplos: `Zeetrex · Cierre mensual · Reporte de gestión · 2027-01`, `Zeetrex · Contrato modelo · Cliente SaaS · 2026-12`.

En GitHub, el mismo nombre en minúsculas y con guiones: `cierre-mensual-reporte-de-gestion-2027-01.md`.

## 3. Subilo a Google Drive

1. Abrí la [carpeta raíz](https://drive.google.com/drive/folders/1143RHehJGziNvfn9BoAe6IT9cYK0EmI_) y entrá a la sección.
2. Arrastrá el archivo o creá el Doc o Sheet directamente ahí.
3. Si es un borrador, agregá `(borrador)` al final del nombre.

## 4. Registralo en GitHub (opcional, recomendado para documentos de texto)

1. Agregá una fila en la tabla "Documentos" del `README.md` de la sección, con el link de Drive.
2. Si el documento es texto (política, proceso, descripción), guardá una versión `.md` en la misma carpeta. Desde Google Docs: **Archivo › Descargar › Markdown (.md)**.
3. Las planillas y los PDFs firmados no se copian a GitHub: alcanza con el link.
4. No subas a GitHub datos sensibles (sueldos individuales, documentos de identidad, claves o contratos firmados con datos personales). Esos quedan solo en Drive.

## 5. O pedíselo a Claude

En el proyecto Zeetrex podés escribir, por ejemplo: "subí este documento al repositorio", adjuntando el archivo o el link. Claude lo ubica en la sección, lo nombra con este formato y actualiza los índices de Drive y GitHub.

## Revisión semanal

Una vez por semana se vacía la **Bandeja de entrada**: cada documento se mueve a su sección y se registra en el índice.
