{% if obj.display %}
   {% if is_own_page %}
{{ obj.id | class_method_format }}
{{ "=" * obj.id | class_method_format | length }}

   {% endif %}
.. py:method:: {% if is_own_page %}{{ obj.id }}{% else %}{{ obj.id | class_method_format }}{% endif %}({{ obj.args|python_types }}){% if obj.return_annotation is not none %} -> {{ obj.return_annotation|python_types }}{% endif %}
   {% for (args, return_annotation) in obj.overloads %}

               {%+ if is_own_page %}{{ obj.id }}{% else %}{{ obj.id }}{% endif %}({{ args }}){% if return_annotation is not none %} -> {{ return_annotation }}{% endif %}
   {% endfor %}
   {% for property in obj.properties %}

   :{{ property }}:
   {% endfor %}
   {% set vsig = obj|verbatim_signature %}
   {% if vsig %}


   .. code-block:: python

      {{ vsig|indent(6) }}
   {% endif %}

   {% if obj.docstring %}

   {{ obj.docstring|indent(3) }}
   {% endif %}
{% endif %}
