from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.enums import TA_LEFT
import re

# Read the markdown file
with open('FINAL_REPORT.md', 'r', encoding='utf-8') as f:
    md_content = f.read()

# Replace Unicode characters with ASCII equivalents
unicode_replacements = {
    '≤': '<=',
    '≥': '>=',
    '–': '-',
    '—': '--',
    '…': '...',
    '×': 'x',
    '÷': '/',
    '±': '+/-',
    '°': ' degrees',
    '²': '^2',
    '³': '^3',
}

for unicode_char, ascii_equiv in unicode_replacements.items():
    md_content = md_content.replace(unicode_char, ascii_equiv)

# Create PDF
doc = SimpleDocTemplate('FINAL_REPORT.pdf', pagesize=letter)
styles = getSampleStyleSheet()
story = []

# Custom styles
title_style = ParagraphStyle(
    'CustomTitle',
    parent=styles['Heading1'],
    fontSize=18,
    spaceAfter=12,
    textColor='black'
)

heading2_style = ParagraphStyle(
    'CustomHeading2',
    parent=styles['Heading2'],
    fontSize=14,
    spaceAfter=10,
    textColor='black'
)

heading3_style = ParagraphStyle(
    'CustomHeading3',
    parent=styles['Heading3'],
    fontSize=12,
    spaceAfter=8,
    textColor='black'
)

body_style = ParagraphStyle(
    'CustomBody',
    parent=styles['BodyText'],
    fontSize=11,
    spaceAfter=6,
    textColor='black'
)

# Parse markdown and add to PDF
lines = md_content.split('\n')
for line in lines:
    line = line.strip()
    if not line:
        story.append(Spacer(1, 0.1 * inch))
        continue
    
    # Headers
    if line.startswith('# '):
        story.append(Paragraph(line[2:], title_style))
    elif line.startswith('## '):
        story.append(Paragraph(line[3:], heading2_style))
    elif line.startswith('### '):
        story.append(Paragraph(line[4:], heading3_style))
    # Bold text
    elif '**' in line:
        # Convert markdown bold to HTML bold
        line = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', line)
        story.append(Paragraph(line, body_style))
    # Bullet points
    elif line.startswith('- '):
        story.append(Paragraph(f'• {line[2:]}', body_style))
    # Regular text
    else:
        story.append(Paragraph(line, body_style))

doc.build(story)
print("PDF created successfully: FINAL_REPORT.pdf")
