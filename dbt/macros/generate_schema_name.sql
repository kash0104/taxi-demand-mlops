{#- Use the layer name (raw / clean / prod) as the schema, instead of dbt's default "main_clean". -#}
{% macro generate_schema_name(custom_schema_name, node) -%}
    {{ (custom_schema_name or target.schema) | trim }}
{%- endmacro %}
