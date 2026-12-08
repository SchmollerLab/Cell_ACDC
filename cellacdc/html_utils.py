import html
import re
import sys
import textwrap

from . import GUI_INSTALLED

from ._palettes import (
    _get_highligth_header_background_rgba, _get_highligth_text_background_rgba
)
from .colors import rgb_uint_to_html_hex

if GUI_INSTALLED:
    from matplotlib.colors import to_hex
import os
from . import tooltips_rst_filepath

is_mac = sys.platform == 'darwin'

RST_NOTE_DIR_RGBA = _get_highligth_header_background_rgba()
RST_NOTE_DIR_HEX_COLOR = rgb_uint_to_html_hex(RST_NOTE_DIR_RGBA[:3])

RST_NOTE_TXT_RGBA = _get_highligth_text_background_rgba()
RST_NOTE_TXT_HEX_COLOR = rgb_uint_to_html_hex(RST_NOTE_TXT_RGBA[:3])

ADMONITION_TYPES = (
    'topic', 
    'admonition', 
    'attention', 
    'caution', 
    'danger', 
    'error', 
    'hint', 
    'important', 
    'note', 
    'seealso', 
    'tip', 
    'todo', 
    'warning', 
    'versionadded', 
    'versionchanged', 
    'deprecated'
)

HTML_TAGS = (
    'code', 'i', 'b', 'br'
)

# Unused (#1350 item 25): commented out, delete later
# def _tag(tag_info='p style="font-size:10px"'):
#     def wrapper(func):
#         @wraps(func)
#         def inner(text):
#             tag = tag_info.split(' ')[0]
#             text = f'<{tag_info}>{text}</{tag}>'
#             return text
#         return inner
#     return wrapper

def tag(text, tag_info='p style="font-size:10pt"'):
    tag = tag_info.split(' ')[0]
    text = f'<{tag_info}>{text}</{tag}>'
    return text

def to_plain_text(html_text):
    html_text = re.sub(r' +', ' ', html_text)
    html_text = html_text.replace('\n ', '\n')
    html_text = html_text.strip('\n')
    html_text = html_text.replace('<code>', '`')
    html_text = html_text.replace('</code>', '`')
    html_text = html_text.replace('<br>', '\n')
    html_text = html_text.replace('<li>', '\n  * ')
    html_text = re.sub(r'</\w+>', '', html_text)
    html_text = re.sub(r'<.+>', '', html_text)
    html_text = html_text.strip('\n')
    return html_text

def href_tag(text, url):
    txt = tag(text, tag_info=f'a href="{url}"')
    return txt

def to_list(items, ordered=False):
    list_tag = 'ol' if ordered else 'ul'
    items_txt = ''.join([f'<li>{item}</li>' for item in items])
    txt = tag(items_txt, tag_info=list_tag)
    return txt

def span(text, color='r', font_size=None, bold=False):
    span_text = f'<span style="">{text}</span>'
    if color is not None:
        try:
            c = to_hex(color)
        except Exception as e:
            if color == 'r':
                c = 'red'
            elif color == 'g':
                c = 'green'
            elif color == 'k':
                c = 'black'
            else:
                c = color
        span_text = f'<span style="color: {c}">{text}</span>'
    if font_size is not None:
        span_text = span_text.replace('">', f'; font-size: {font_size};">')
    if bold:
        span_text = span_text.replace('">', f'; font-weight:bold;">')
    return span_text

# Unused (#1350 item 25): commented out, delete later
# def css_head(txt):
#     # if is_mac:
#     #     txt = txt.replace(',', ',&nbsp;')
#     s = (f"""
#     <!DOCTYPE html>
#     <html>
#     <head>
#     <style type="text/css">
#             {txt}
#     </style>
#     </head>
#     """)
#     return s

# Unused (#1350 item 25): commented out, delete later
# def html_body(txt):
#     if is_mac:
#         txt = txt.replace(',', ',&nbsp;')
#     s = (f"""
#     <body>
#         {txt}
#     </body>
#     </html>
#     """)
#     return s

def paragraph(txt, font_size='13px', font_color=None, wrap=True, center=False):
    # if is_mac:
    #     # Qt < 5.15.3 has a bug on macOS and the space after comma and perdiod
    #     # are super small. Force a non-breaking space (except for 'e.g.,').
    #     txt = txt.replace(',', ',&nbsp;')
    #     txt = txt.replace('.', '.&nbsp;')
    #     txt = txt.replace('e.&nbsp;g.&nbsp;', 'e.g.')
    #     txt = txt.replace('.&nbsp;.&nbsp;.&nbsp;', '...')
    #     txt = txt.replace('i.&nbsp;e.&nbsp;', 'i.e.')
    #     txt = txt.replace('etc.&nbsp;)', 'etc.)')
    if not wrap:
        txt = txt.replace(' ', '&nbsp;')
    if font_color is None:
        s = (f"""
        <p style="font-size:{font_size};">
            {txt}
        </p>
        """)
    else:
        s = (f"""
        <p style="font-size:{font_size}; color:{font_color}">
            {txt}
        </p>
        """)
    if center:
        s = re.sub(r'<p style="(.*)">', r'<p style="\1; text-align:center">', s)
    return s

def rst_urls_to_html(rst_text):
    links = re.findall(r'`(.*) ?<(.*)>`_', rst_text)
    html_text = rst_text
    for text, link in links:
        if not text:
            text = link
        repl = href_tag(text.rstrip(), link)
        pattern = fr'`{text} ?<{link}>`_'
        html_text = re.sub(pattern, repl, html_text)
    return html_text

def rst_to_html(rst_text, parse_urls=False, keep_spacing=False):
    if parse_urls:
        rst_text = rst_urls_to_html(rst_text)
    valid_chars = r'[,A-Za-z0-9μ\-\.=_ \<\>\(\)\\\&;]'
    html_text = re.sub(rf'\`\`([^\`]*)\`\`', r'<code>\1</code>', rst_text)
    html_text = re.sub(rf'\`([^\`]*)\`', r'<code>\1</code>', html_text)
    html_text = html_text.replace('<', '&lt;').replace('>', '&gt;')
    
    # Insert back the allowed html tags as actual tags
    for html_tag in HTML_TAGS:
        html_text = html_text.replace(f'&lt;{html_tag}&gt;', f'<{html_tag}>')
        html_text = html_text.replace(f'&lt;/{html_tag}&gt;', f'</{html_tag}>')
        
    html_text = html_text.replace('\n', '<br>')
    if keep_spacing:
        html_text = re.sub(
            r'(\s\s+)', lambda m: '&nbsp;'*len(m.group(0)), html_text
        )
    return html_text

def rst_docstring_filter_args(rst_doc, args_to_keep):
    start_idx = rst_doc.find('Parameters')
    before_params_text = rst_doc[:start_idx]
    start_params_idx = before_params_text.rfind('\n') + 1
    
    params_text = rst_doc[start_params_idx:]    
    numls = len(params_text) - len(params_text.lstrip())
    ul = ' '*numls + '-'*len('Parameters')
    section = ' '*numls + 'Parameters'
    section_header = f'{section}\n{ul}\n'
    
    found_end = re.findall(r'\n *\n', params_text)
    if not found_end:
        stop_idx = None
    else:
        stop_idx = params_text.find(found_end[0])
    
    params_text = params_text[:stop_idx]
    filtered_params_text = params_text
    found_args = re.findall(r'([A-Za-z0-9_]+) \: (.*)', params_text)
    for a, (arg_name, arg_dtype) in enumerate(found_args):
        if arg_name in args_to_keep:
            continue
        
        arg_doc = f' {arg_name} : {arg_dtype}'
        start_idx = filtered_params_text.find(arg_doc) + 1
        
        if a+1 == len(found_args):
            stop_idx = None
        else:
            next_arg, next_arg_type = found_args[a+1]
            next_arg_doc = f' {next_arg} : {next_arg_type}'
            stop_idx = filtered_params_text.find(next_arg_doc)
        
        text_to_remove = filtered_params_text[start_idx:stop_idx]
        filtered_params_text = filtered_params_text.replace(text_to_remove, '')
    
    filtered_params_text = filtered_params_text.rstrip().rstrip('\n')
    filtered_doc = rst_doc.replace(params_text, filtered_params_text)
    return filtered_doc

def rst_docstring_to_html(rst_doc: str, args_subset=None):
    html_text = rst_doc
    # ignore lines which start with a #
    html_new = ''
    for line in html_text.split('\n'):
        try:
            first_char = line.lstrip()[0]
        except IndexError:
            first_char = ''
            
        if first_char == '#':
            continue
        html_new += line + '\n'

    html_text = html_new
    
    if args_subset is not None:
        html_text = rst_docstring_filter_args(html_text, args_subset)
    
    # Replace args with indented `bold : italic`
    found_args = re.findall(r'([A-Za-z0-9_]+) \: (.*)', html_text)
    for a, (arg_name, arg_dtype) in enumerate(found_args):
        arg_doc = f' {arg_name} : {arg_dtype}'        
        html_text = html_text.replace(
            arg_doc, 
            f'<br>&nbsp;&nbsp;<b>{arg_name} : <i>{arg_dtype}</i></b>',
        )
    
    # Indent description of arg more
    admon_sections = []
    found_sections = re.findall(r'([A-Za-z ]+)\n *[\-]+\n', rst_doc)
    for s, section in enumerate(found_sections):
        section_lstrip = section.lstrip()
        section_admon = section_lstrip.replace(' ', '').lower()
        if section_admon in ADMONITION_TYPES:
            admon_sections.append(section)
            continue
        
        numls = len(section) - len(section_lstrip)
        ul = ' '*numls + '-'*len(section_lstrip)
        section_header = f'{section}\n{ul}\n'
        start_idx = html_text.find(section_header) + len(section_header)
        if s+1 == len(found_sections):
            stop_idx = None
        else:
            next_section = found_sections[s+1]
            stop_idx = html_text.find(next_section)
        
        section_text = html_text[start_idx:stop_idx]
        section_indented = re.sub(
            r'(\n\s\s+)', '<br>&nbsp;&nbsp;&nbsp;&nbsp;', section_text
        )
        
        html_text = list(html_text)
        html_text[start_idx:stop_idx] = section_indented
        html_text = ''.join(html_text)
    
    # Replace section header with 16px bold html
    for section in found_sections:
        if section in admon_sections:
            continue
        
        section_lstrip = section.lstrip()       
        numls = len(section) - len(section_lstrip)
        ul = ' '*numls + '-'*len(section_lstrip)
        html_text = html_text.replace(
            f'{section}\n{ul}', 
            span(section.strip(), font_size='16px', color=None, bold=True)
        )
    
    # Replace admonition sections with html table
    for admon_section in admon_sections:
        section_lstrip = admon_section.lstrip()       
        numls = len(admon_section) - len(section_lstrip)
        ul = ' '*numls + '-'*len(section_lstrip)
        section_header = f'{admon_section}\n{ul}\n'
        
        start_idx = html_text.find(section_header) + len(section_header)
        section_text = html_text[start_idx:]
        found_end = re.findall(r'\n *\n', section_text)
        if not found_end:
            stop_idx = None
        else:
            stop_idx = section_text.find(found_end[0])
        
        section_text = section_text[:stop_idx]
        html_admon = to_admonition(section_text, admonition_type=section_lstrip)
        html_text = html_text.replace(section_text, html_admon)
        html_text = html_text.replace(section_header, '')
    
    # Replace last charachaters to html
    html_text = rst_urls_to_html(html_text)
    html_text = html_text.replace('\n', '<br>')
    html_text = re.sub(rf'\`\`([^\`]*)\`\`', r'<code>\1</code>', html_text)
    html_text = re.sub(rf'\`([^\`]*)\`', r'<code>\1</code>', html_text)
    
    return html_text

def to_admonition(text, admonition_type='note'):
    if text.find('<br>') == -1:
        wrapped_list = textwrap.wrap(text, width=130)
        text = '<br>'.join(wrapped_list)
    title = admonition_type.capitalize()
    title_row = tag(
        f'<td><b>! {title}</b></td>', 
        tag_info=f'tr bgcolor="{RST_NOTE_DIR_HEX_COLOR}"'
    )
    text_row = tag(
        f'<td>{text}</td>', 
        tag_info=f'tr bgcolor="{RST_NOTE_TXT_HEX_COLOR}"'
    )
    admonition_html = (
        '<table cellspacing=0 cellpadding=5 width=100%>'
        f'{title_row}{text_row}'
        '</table><br>'
    )
    return admonition_html

def to_note(note_text):
    note_html = to_admonition(note_text, admonition_type='note')
    return note_html

# Syntax highlighting html
func_color = (111/255,66/255,205/255) # purplish
kwargs_color = (208/255,88/255,9/255) # reddish/orange
class_color = (215/255,58/255,73/255) # reddish
blue_color = (0/255,92/255,197/255) # blueish
class_sh = span('<i>class</i>', color=class_color)
def_sh = span('<i>def</i>', color=class_color)
if_sh = span('<i>if</i>', color=class_color)
elif_sh = span('<i>elif</i>', color=class_color)
kwargs_sh = span('**kwargs', color=kwargs_color)
Model_sh = span('Model', color=func_color)
segment_sh = span('segment', color=func_color)
add_prompt_sh = span('add_prompt', color=func_color)
predict_sh = span('predict', color=func_color)
CV_sh = span('CV', color=func_color)
init_sh = span('__init__', color=blue_color)
myModel_sh = span('MyModel', color=func_color)
return_sh = span('<i>return</i>', color=class_color)
equal_sh = span('=', color=class_color)
open_par_sh = span('(', color=blue_color)
close_par_sh = span(')', color=blue_color)
image_sh = span('image', color=kwargs_color)
from_sh = span('<i>from</i>', color=class_color)
import_sh = span('<i>import</i>', color=class_color)
is_not_sh = span('is not', color=class_color)
np_mean_sh = span('np.mean', color=class_color)
np_std_sh = span('np.std', color=class_color)

import textwrap

table_style_header = textwrap.dedent('''\
        <table style="border-collapse: collapse; width: 100%; 
        border: 1px solid black; padding: 5px; text-align: left;">
''')

def urls_to_html(text: str) -> str:
    pattern = r'https?://[^\s<>"\']+'

    def replace(match):
        url = match.group(0)

        # Exclude common trailing punctuation from the link
        trailing = ''
        while url and url[-1] in '.,;:!?)]}':
            trailing = url[-1] + trailing
            url = url[:-1]

        escaped_url = html.escape(url, quote=True)
        return f'<a href="{escaped_url}">{html.escape(url)}</a>{trailing}'

    return re.sub(pattern, replace, text)


def format_bullet_points(text): #indentation for bullet points in tooltips. Implementation not robust
    lines = text.split('\n')
    formatted_lines = []
    indent = False
    indentNo = 0

    for line in lines:
        if line.strip().startswith("* "):
            indent = True
            formatted_line = line
            indentNo = len(line) - len(line.lstrip())
        else:
            indentNoComp = len(line) - len(line.lstrip())
            if indent == True and indentNo == indentNoComp:
                formatted_line = " " * 2 + line
            else:
                formatted_line = line
                indent = False

        formatted_lines.append(formatted_line)

    return '\n'.join(formatted_lines)   

def format_number_list(text): #indentation for number points in tooltips. Implementation not robust
    lines = text.split('\n')
    formatted_lines = []
    indent = False
    indentNo = 0

    for line in lines:
        if line.strip().startswith((
                "0. ", "1. ", "2. ", "3. ", "4. ", 
                "5. ", "6. ", "7. ", "8. ", "9. "
            )):
            indent = True
            formatted_line = line
            indentNo = len(line) - len(line.lstrip())
        else:
            indentNoComp = len(line) - len(line.lstrip())
            if indent == True and indentNo == indentNoComp:
                formatted_line = " " * 3 + line
            else:
                formatted_line = line
                indent = False

        formatted_lines.append(formatted_line)

    return '\n'.join(formatted_lines)

def autoLineBreak(text, length): #automatic line breaking for tooltips. Keeps indentation with spaces and preexisting line breaks
    lines = []
    current_line = []

    # Split the text into lines while preserving existing newline characters
    existing_lines = text.split('\n')

    for existing_line in existing_lines:
        # Calculate the indentation for the current line
        indent = len(existing_line) - len(existing_line.lstrip())
        words = existing_line.lstrip().split()  # Split each line into words

        for word in words:
            if len(' '.join(current_line + [word])) + indent <= length:
                current_line.append(word)
            else:
                lines.append(' ' * indent + ' '.join(current_line))
                current_line = [word]

        if current_line:  # Add any remaining words as the last line
            lines.append(' ' * indent + ' '.join(current_line))

        # Reset the current line for the next existing line
        current_line = []

    return '\n'.join(lines)

def get_tooltips_from_docs(for_search=False): 
    # gets tooltips for GUI from .\Cell_ACDC\docs\source\tooltips.rst
    var_pattern = r"\|(\S*)\|"
    shortcut_pattern = r"\*\*(\".*\")\):\*\*"
    title_pattern = r"\*\*(.*)\(\*\*"

    if not os.path.exists(tooltips_rst_filepath):
        return {}
    
    with open(tooltips_rst_filepath, "r") as file:
        lines = file.readlines()

    new_lines = []
    for line in lines:
        if not (line.startswith("..") or line.startswith("    :target:") or line.startswith("    :alt:") or line.startswith("    :width:") or line.startswith("    :height:") or line==""):
            new_lines.append(line)
    lines = new_lines

    non_empty_lines = [line.replace("\n", "") for line in lines if line.strip()] #also removes \n from lines
    lines = non_empty_lines

    if not for_search:
        tipdict = {}
    else:
        tipdict = []

    for i, line in enumerate(lines):
        match = re.search(var_pattern, line)
        if match:
            name = match.group(1)

            title = re.search(title_pattern, line).group(1)

            shortcut = re.search(shortcut_pattern, line)
            if shortcut:
                shortcut = shortcut.group(1)
            else:
                shortcut = "\"No shortcut\""

            desc = line.split("):**")[1].lstrip(" ")

            appSameLine = False

            if desc == "":
                appSameLine = True

            descList = []
            i += 1
            for followLine in lines[i:]:
                followMatch = re.search(var_pattern, followLine)
                if followMatch or followLine.startswith("* **"):
                    break
                else:                    
                    descList.append(followLine)

            if descList != []:
                if descList[-1].startswith("----"):
                    descList.pop(-1)
                    descList.pop(-1)


            for entry in descList:

                entry = entry.replace("| ", "")

                if entry.startswith(" " * 4):
                    stripped_string = entry[4:]
                else:
                    stripped_string = entry
                entry = stripped_string

                if appSameLine == False:
                    entry = "\n" + entry
                else:
                    appSameLine = False

                desc += entry
                
            if not for_search:
                desc = autoLineBreak(desc, 60)
                desc = format_bullet_points(desc)
                desc = format_number_list(desc)

                tipdict[name] = f"Name: {title}\nShortcut: {shortcut}\n\n{desc}"
            else:
                tipdict.append({
                    'name': title,
                    'shortcut': shortcut,
                    'tooltip': desc,
                    'id': name
                })
    return tipdict
