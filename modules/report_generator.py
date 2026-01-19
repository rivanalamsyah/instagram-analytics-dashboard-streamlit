"""
Report generation utilities for Instagram analytics
"""
import pandas as pd
import numpy as np
import io
import base64
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import logging
from fpdf import FPDF
import xlsxwriter
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

logger = logging.getLogger(__name__)

class InstagramReportGenerator:
    """Generates comprehensive reports for Instagram analytics"""
    
    def __init__(self):
        self.report_templates = self._initialize_report_templates()
        
    def _initialize_report_templates(self) -> Dict:
        """Initialize report templates"""
        return {
            'executive_summary': {
                'title': 'Executive Summary',
                'sections': ['key_metrics', 'performance_overview', 'top_insights', 'recommendations_summary']
            },
            'detailed_analysis': {
                'title': 'Detailed Analysis',
                'sections': ['engagement_analysis', 'content_analysis', 'timing_analysis', 'sentiment_analysis']
            },
            'strategic_recommendations': {
                'title': 'Strategic Recommendations',
                'sections': ['priority_recommendations', 'implementation_plan', 'expected_impact']
            }
        }
    
    def generate_pdf_report(self, df: pd.DataFrame, kpis: Dict, 
                           recommendations: Dict, analysis_results: Dict) -> bytes:
        """Generate comprehensive PDF report"""
        try:
            pdf = InstagramPDFReport()
            pdf.set_title(f"Instagram Analytics Report - @hamcoapparel_")
            pdf.set_author("Instagram Analytics Dashboard")
            
            # Add cover page
            pdf.add_cover_page()
            
            # Add table of contents
            pdf.add_table_of_contents()
            
            # Add executive summary
            pdf.add_executive_summary(kpis, recommendations)
            
            # Add detailed analysis
            pdf.add_detailed_analysis(kpis, analysis_results)
            
            # Add recommendations
            pdf.add_recommendations(recommendations)
            
            # Add appendix
            pdf.add_appendix(df)
            
            # Generate PDF bytes
            pdf_output = pdf.output(dest='S').encode('latin-1')
            
            logger.info("PDF report generated successfully")
            return pdf_output
            
        except Exception as e:
            logger.error(f"Error generating PDF report: {str(e)}")
            raise
    
    def generate_excel_report(self, df: pd.DataFrame, kpis: Dict, 
                            recommendations: Dict, analysis_results: Dict) -> bytes:
        """Generate comprehensive Excel report"""
        try:
            output = io.BytesIO()
            
            with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
                workbook = writer.book
                
                # Define formats
                header_format = workbook.add_format({
                    'bold': True,
                    'text_wrap': True,
                    'valign': 'top',
                    'fg_color': '#4F81BD',
                    'font_color': 'white',
                    'border': 1
                })
                
                number_format = workbook.add_format({'num_format': '#,##0.00'})
                percentage_format = workbook.add_format({'num_format': '0.00%'})
                
                # Summary sheet
                self._create_summary_sheet(writer, kpis, header_format, number_format, percentage_format)
                
                # KPIs sheet
                self._create_kpis_sheet(writer, kpis, header_format, number_format, percentage_format)
                
                # Posts data sheet
                self._create_posts_data_sheet(writer, df, header_format, number_format)
                
                # Recommendations sheet
                self._create_recommendations_sheet(writer, recommendations, header_format)
                
                # Analysis results sheet
                self._create_analysis_sheet(writer, analysis_results, header_format, number_format)
                
                # Charts sheet
                self._create_charts_sheet(writer, df, kpis, workbook)
            
            output.seek(0)
            logger.info("Excel report generated successfully")
            return output.getvalue()
            
        except Exception as e:
            logger.error(f"Error generating Excel report: {str(e)}")
            raise
    
    def _create_summary_sheet(self, writer, kpis: Dict, header_format, number_format, percentage_format):
        """Create summary sheet"""
        worksheet = writer.sheets.add('Summary')
        
        # Title
        worksheet.write('A1', 'Instagram Analytics Summary', header_format)
        worksheet.merge_range('A1:B1', 'Instagram Analytics Summary', header_format)
        
        # Generation info
        worksheet.write('A3', 'Generated:')
        worksheet.write('B3', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        
        worksheet.write('A4', 'Account:')
        worksheet.write('B4', '@hamcoapparel_')
        
        # Key metrics
        row = 6
        worksheet.write(row, 0, 'Key Metrics', header_format)
        worksheet.merge_range(row, 0, row, 1, 'Key Metrics', header_format)
        row += 1
        
        if 'basic_metrics' in kpis:
            basic = kpis['basic_metrics']
            metrics = [
                ('Total Posts', basic.get('total_posts', 0)),
                ('Avg Engagement Rate', basic.get('avg_engagement_rate', 0)),
                ('Total Reach', basic.get('total_reach', 0)),
                ('Avg Likes per Post', basic.get('avg_likes_per_post', 0))
            ]
            
            for metric_name, value in metrics:
                worksheet.write(row, 0, metric_name)
                if 'Rate' in metric_name:
                    worksheet.write(row, 1, value / 100, percentage_format)
                else:
                    worksheet.write(row, 1, value, number_format)
                row += 1
        
        # Performance score
        if 'overall_performance_score' in kpis:
            row += 1
            worksheet.write(row, 0, 'Overall Performance Score', header_format)
            worksheet.merge_range(row, 0, row, 1, 'Overall Performance Score', header_format)
            row += 1
            
            overall = kpis['overall_performance_score']
            worksheet.write(row, 0, 'Score')
            worksheet.write(row, 1, overall.get('overall_score', 0), number_format)
            row += 1
            
            worksheet.write(row, 0, 'Grade')
            worksheet.write(row, 1, overall.get('grade', 'N/A'))
            row += 1
        
        # Set column widths
        worksheet.set_column('A:A', 25)
        worksheet.set_column('B:B', 15)
    
    def _create_kpis_sheet(self, writer, kpis: Dict, header_format, number_format, percentage_format):
        """Create KPIs sheet"""
        worksheet = writer.sheets.add('KPIs')
        
        # Title
        worksheet.write('A1', 'Key Performance Indicators', header_format)
        worksheet.merge_range('A1:C1', 'Key Performance Indicators', header_format)
        
        # Headers
        headers = ['Category', 'Metric', 'Value']
        for col, header in enumerate(headers):
            worksheet.write(2, col, header, header_format)
        
        row = 3
        
        # Basic metrics
        if 'basic_metrics' in kpis:
            worksheet.write(row, 0, 'Basic Metrics', header_format)
            worksheet.merge_range(row, 0, row, 2, 'Basic Metrics', header_format)
            row += 1
            
            basic = kpis['basic_metrics']
            for metric, value in basic.items():
                worksheet.write(row, 0, 'Basic')
                worksheet.write(row, 1, metric.replace('_', ' ').title())
                if isinstance(value, float):
                    worksheet.write(row, 2, value, number_format)
                else:
                    worksheet.write(row, 2, value)
                row += 1
        
        # Engagement metrics
        if 'engagement_metrics' in kpis:
            worksheet.write(row, 0, 'Engagement Metrics', header_format)
            worksheet.merge_range(row, 0, row, 2, 'Engagement Metrics', header_format)
            row += 1
            
            engagement = kpis['engagement_metrics']
            for metric, value in engagement.items():
                if isinstance(value, dict):
                    for sub_metric, sub_value in value.items():
                        worksheet.write(row, 0, 'Engagement')
                        worksheet.write(row, 1, f"{metric.replace('_', ' ').title()} - {sub_metric.replace('_', ' ').title()}")
                        if isinstance(sub_value, float):
                            worksheet.write(row, 2, sub_value, number_format)
                        else:
                            worksheet.write(row, 2, sub_value)
                        row += 1
                else:
                    worksheet.write(row, 0, 'Engagement')
                    worksheet.write(row, 1, metric.replace('_', ' ').title())
                    if isinstance(value, float):
                        worksheet.write(row, 2, value, number_format)
                    else:
                        worksheet.write(row, 2, value)
                    row += 1
        
        # Set column widths
        worksheet.set_column('A:A', 15)
        worksheet.set_column('B:B', 30)
        worksheet.set_column('C:C', 15)
    
    def _create_posts_data_sheet(self, writer, df: pd.DataFrame, header_format, number_format):
        """Create posts data sheet"""
        worksheet = writer.sheets.add('Posts Data')
        
        # Write headers
        for col, header in enumerate(df.columns):
            worksheet.write(0, col, header, header_format)
        
        # Write data
        for row, (_, data_row) in enumerate(df.iterrows(), start=1):
            for col, value in enumerate(data_row):
                if pd.isna(value):
                    worksheet.write(row, col, '')
                elif isinstance(value, (int, float)):
                    worksheet.write(row, col, value, number_format)
                else:
                    worksheet.write(row, col, str(value))
        
        # Set column widths
        for col in range(len(df.columns)):
            worksheet.set_column(col, col, 15)
    
    def _create_recommendations_sheet(self, writer, recommendations: Dict, header_format):
        """Create recommendations sheet"""
        worksheet = writer.sheets.add('Recommendations')
        
        # Title
        worksheet.write('A1', 'Strategic Recommendations', header_format)
        worksheet.merge_range('A1:F1', 'Strategic Recommendations', header_format)
        
        # Headers
        headers = ['Priority', 'Category', 'Title', 'Description', 'Action', 'Expected Impact']
        for col, header in enumerate(headers):
            worksheet.write(2, col, header, header_format)
        
        row = 3
        
        # Write recommendations
        if 'all_recommendations' in recommendations:
            all_recs = recommendations['all_recommendations']
            for rec in all_recs:
                worksheet.write(row, 0, rec.get('priority', ''))
                worksheet.write(row, 1, rec.get('category', ''))
                worksheet.write(row, 2, rec.get('title', ''))
                worksheet.write(row, 3, rec.get('description', ''))
                worksheet.write(row, 4, rec.get('action', ''))
                worksheet.write(row, 5, rec.get('expected_impact', ''))
                row += 1
        
        # Set column widths
        worksheet.set_column('A:A', 10)
        worksheet.set_column('B:B', 15)
        worksheet.set_column('C:C', 25)
        worksheet.set_column('D:D', 40)
        worksheet.set_column('E:E', 40)
        worksheet.set_column('F:F', 25)
    
    def _create_analysis_sheet(self, writer, analysis_results: Dict, header_format, number_format):
        """Create analysis results sheet"""
        worksheet = writer.sheets.add('Analysis Results')
        
        # Title
        worksheet.write('A1', 'Analysis Results', header_format)
        worksheet.merge_range('A1:C1', 'Analysis Results', header_format)
        
        row = 3
        
        # Write analysis results
        for category, results in analysis_results.items():
            if isinstance(results, dict):
                worksheet.write(row, 0, category.replace('_', ' ').title(), header_format)
                worksheet.merge_range(row, 0, row, 2, category.replace('_', ' ').title(), header_format)
                row += 1
                
                for key, value in results.items():
                    if isinstance(value, (int, float)):
                        worksheet.write(row, 0, key.replace('_', ' ').title())
                        worksheet.write(row, 1, value, number_format)
                        row += 1
                    elif isinstance(value, dict):
                        worksheet.write(row, 0, key.replace('_', ' ').title())
                        worksheet.write(row, 1, str(value))
                        row += 1
                    else:
                        worksheet.write(row, 0, key.replace('_', ' ').title())
                        worksheet.write(row, 1, str(value))
                        row += 1
        
        # Set column widths
        worksheet.set_column('A:A', 25)
        worksheet.set_column('B:B', 20)
        worksheet.set_column('C:C', 15)
    
    def _create_charts_sheet(self, writer, df: pd.DataFrame, kpis: Dict, workbook):
        """Create charts sheet"""
        worksheet = writer.sheets.add('Charts')
        
        # Create engagement trend chart
        if 'date' in df.columns and 'engagement_rate' in df.columns:
            # Prepare data
            chart_data = df[['date', 'engagement_rate']].copy()
            chart_data['date'] = pd.to_datetime(chart_data['date'])
            chart_data = chart_data.sort_values('date')
            
            # Add data to worksheet
            worksheet.write('A1', 'Date')
            worksheet.write('B1', 'Engagement Rate')
            
            for row, (_, data_row) in enumerate(chart_data.iterrows(), start=2):
                worksheet.write(row, 0, data_row['date'].strftime('%Y-%m-%d'))
                worksheet.write(row, 1, data_row['engagement_rate'])
            
            # Create chart
            chart = workbook.add_chart({'type': 'line'})
            chart.add_series({
                'categories': ['Charts', 1, 0, len(chart_data) + 1, 0],
                'values': ['Charts', 1, 1, len(chart_data) + 1, 1],
                'name': 'Engagement Rate'
            })
            
            chart.set_title({'name': 'Engagement Rate Trend'})
            chart.set_x_axis({'name': 'Date'})
            chart.set_y_axis({'name': 'Engagement Rate (%)'})
            
            worksheet.insert_chart('D2', chart)
        
        # Create content type performance chart
        if 'type' in df.columns and 'engagement_rate' in df.columns:
            type_performance = df.groupby('type')['engagement_rate'].mean().reset_index()
            
            # Add data to worksheet
            worksheet.write('A20', 'Content Type')
            worksheet.write('B20', 'Avg Engagement Rate')
            
            for row, (_, data_row) in enumerate(type_performance.iterrows(), start=21):
                worksheet.write(row, 0, data_row['type'])
                worksheet.write(row, 1, data_row['engagement_rate'])
            
            # Create chart
            chart = workbook.add_chart({'type': 'column'})
            chart.add_series({
                'categories': ['Charts', 20, 0, 20 + len(type_performance) - 1, 0],
                'values': ['Charts', 20, 1, 20 + len(type_performance) - 1, 1],
                'name': 'Avg Engagement Rate'
            })
            
            chart.set_title({'name': 'Engagement Rate by Content Type'})
            chart.set_x_axis({'name': 'Content Type'})
            chart.set_y_axis({'name': 'Engagement Rate (%)'})
            
            worksheet.insert_chart('D20', chart)
    
    def generate_json_report(self, df: pd.DataFrame, kpis: Dict, 
                           recommendations: Dict, analysis_results: Dict) -> str:
        """Generate JSON report"""
        try:
            report_data = {
                'metadata': {
                    'generated_at': datetime.now().isoformat(),
                    'account': '@hamcoapparel_',
                    'report_version': '1.0',
                    'data_period': {
                        'start': df['date'].min() if 'date' in df.columns else None,
                        'end': df['date'].max() if 'date' in df.columns else None,
                        'total_posts': len(df)
                    }
                },
                'kpis': kpis,
                'recommendations': recommendations,
                'analysis_results': analysis_results,
                'data_summary': {
                    'columns': list(df.columns),
                    'total_records': len(df),
                    'date_range': {
                        'start': df['date'].min() if 'date' in df.columns else None,
                        'end': df['date'].max() if 'date' in df.columns else None
                    }
                }
            }
            
            import json
            json_report = json.dumps(report_data, indent=2, default=str)
            
            logger.info("JSON report generated successfully")
            return json_report
            
        except Exception as e:
            logger.error(f"Error generating JSON report: {str(e)}")
            raise
    
    def generate_csv_exports(self, df: pd.DataFrame, kpis: Dict, 
                           recommendations: Dict) -> Dict[str, str]:
        """Generate CSV exports for different data types"""
        try:
            csv_exports = {}
            
            # Posts data CSV
            csv_exports['posts_data'] = df.to_csv(index=False)
            
            # KPIs CSV
            kpi_data = []
            for category, metrics in kpis.items():
                if isinstance(metrics, dict):
                    for metric, value in metrics.items():
                        if isinstance(value, (int, float, str)):
                            kpi_data.append({
                                'category': category,
                                'metric': metric,
                                'value': value
                            })
            
            kpi_df = pd.DataFrame(kpi_data)
            csv_exports['kpis'] = kpi_df.to_csv(index=False)
            
            # Recommendations CSV
            if 'all_recommendations' in recommendations:
                rec_df = pd.DataFrame(recommendations['all_recommendations'])
                csv_exports['recommendations'] = rec_df.to_csv(index=False)
            
            logger.info("CSV exports generated successfully")
            return csv_exports
            
        except Exception as e:
            logger.error(f"Error generating CSV exports: {str(e)}")
            raise

class InstagramPDFReport(FPDF):
    """Custom PDF class for Instagram reports"""
    
    def __init__(self):
        super().__init__()
        self.set_auto_page_break(auto=True, margin=15)
        self.set_margins(15, 15, 15)
        
    def header(self):
        """Header for each page"""
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Instagram Analytics Report - @hamcoapparel_', 0, 0, 'C')
        self.ln(10)
    
    def footer(self):
        """Footer for each page"""
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')
    
    def add_cover_page(self):
        """Add cover page"""
        self.add_page()
        
        # Title
        self.set_font('Arial', 'B', 24)
        self.cell(0, 20, 'Instagram Analytics Report', 0, 1, 'C')
        
        # Account name
        self.set_font('Arial', 'B', 18)
        self.cell(0, 15, '@hamcoapparel_', 0, 1, 'C')
        
        # Date
        self.set_font('Arial', 'I', 12)
        self.cell(0, 10, f'Generated on {datetime.now().strftime("%B %d, %Y")}', 0, 1, 'C')
        
        # Add some space
        self.ln(30)
        
        # Report overview
        self.set_font('Arial', 'B', 14)
        self.cell(0, 10, 'Report Overview', 0, 1, 'L')
        
        self.set_font('Arial', '', 12)
        overview_text = """
        This comprehensive report provides detailed insights into your Instagram performance,
        including engagement metrics, content analysis, sentiment analysis, and strategic
        recommendations to optimize your social media presence.
        
        Key sections include:
        • Executive Summary
        • Detailed Performance Analysis
        • Strategic Recommendations
        • Implementation Plan
        """
        
        self.multi_cell(0, 8, overview_text)
    
    def add_table_of_contents(self):
        """Add table of contents"""
        self.add_page()
        
        self.set_font('Arial', 'B', 16)
        self.cell(0, 15, 'Table of Contents', 0, 1, 'C')
        
        self.ln(10)
        
        self.set_font('Arial', '', 12)
        toc_items = [
            ('Executive Summary', 3),
            ('Detailed Analysis', 4),
            ('Strategic Recommendations', 5),
            ('Appendix', 6)
        ]
        
        for item, page in toc_items:
            self.cell(0, 8, f'{item} .......................................... {page}', 0, 1, 'L')
    
    def add_executive_summary(self, kpis: Dict, recommendations: Dict):
        """Add executive summary"""
        self.add_page()
        
        self.set_font('Arial', 'B', 16)
        self.cell(0, 15, 'Executive Summary', 0, 1, 'C')
        
        self.ln(10)
        
        # Key metrics
        self.set_font('Arial', 'B', 14)
        self.cell(0, 10, 'Key Performance Indicators', 0, 1, 'L')
        
        self.set_font('Arial', '', 12)
        
        if 'basic_metrics' in kpis:
            basic = kpis['basic_metrics']
            metrics_text = f"""
            Total Posts: {basic.get('total_posts', 0):,}
            Average Engagement Rate: {basic.get('avg_engagement_rate', 0):.2f}%
            Total Reach: {basic.get('total_reach', 0):,}
            Average Likes per Post: {basic.get('avg_likes_per_post', 0):.1f}
            """
            self.multi_cell(0, 8, metrics_text)
        
        self.ln(10)
        
        # Overall performance
        if 'overall_performance_score' in kpis:
            self.set_font('Arial', 'B', 14)
            self.cell(0, 10, 'Overall Performance', 0, 1, 'L')
            
            self.set_font('Arial', '', 12)
            overall = kpis['overall_performance_score']
            performance_text = f"""
            Performance Score: {overall.get('overall_score', 0):.1f}/100
            Performance Grade: {overall.get('grade', 'N/A')}
            """
            self.multi_cell(0, 8, performance_text)
        
        self.ln(10)
        
        # Top recommendations
        self.set_font('Arial', 'B', 14)
        self.cell(0, 10, 'Top Recommendations', 0, 1, 'L')
        
        self.set_font('Arial', '', 12)
        if 'all_recommendations' in recommendations:
            top_recs = recommendations['all_recommendations'][:3]
            for i, rec in enumerate(top_recs, 1):
                rec_text = f"""
                {i}. {rec.get('title', 'N/A')}
                {rec.get('description', 'N/A')}
                Action: {rec.get('action', 'N/A')}
                """
                self.multi_cell(0, 8, rec_text)
                self.ln(5)
    
    def add_detailed_analysis(self, kpis: Dict, analysis_results: Dict):
        """Add detailed analysis"""
        self.add_page()
        
        self.set_font('Arial', 'B', 16)
        self.cell(0, 15, 'Detailed Analysis', 0, 1, 'C')
        
        self.ln(10)
        
        # Engagement analysis
        self.set_font('Arial', 'B', 14)
        self.cell(0, 10, 'Engagement Analysis', 0, 1, 'L')
        
        self.set_font('Arial', '', 12)
        if 'engagement_metrics' in kpis:
            engagement = kpis['engagement_metrics']
            engagement_text = f"""
            Average Engagement Rate: {engagement.get('avg_engagement_rate', 0):.2f}%
            Engagement Consistency: {engagement.get('engagement_consistency', 0):.2f}
            High Performing Posts: {engagement.get('high_performing_posts', {}).get('count', 0)}
            """
            self.multi_cell(0, 8, engagement_text)
        
        self.ln(10)
        
        # Content analysis
        self.set_font('Arial', 'B', 14)
        self.cell(0, 10, 'Content Analysis', 0, 1, 'L')
        
        self.set_font('Arial', '', 12)
        if 'content_performance' in kpis:
            content = kpis['content_performance']
            content_text = f"""
            Content Performance Index: {content.get('avg_cpi', 0):.1f}
            Content Quality Grade: {self._get_grade_from_score(content.get('avg_cpi', 0))}
            """
            self.multi_cell(0, 8, content_text)
    
    def add_recommendations(self, recommendations: Dict):
        """Add recommendations section"""
        self.add_page()
        
        self.set_font('Arial', 'B', 16)
        self.cell(0, 15, 'Strategic Recommendations', 0, 1, 'C')
        
        self.ln(10)
        
        if 'all_recommendations' in recommendations:
            all_recs = recommendations['all_recommendations']
            
            # Group by priority
            high_priority = [r for r in all_recs if r.get('priority') == 'high']
            medium_priority = [r for r in all_recs if r.get('priority') == 'medium']
            low_priority = [r for r in all_recs if r.get('priority') == 'low']
            
            # High priority recommendations
            if high_priority:
                self.set_font('Arial', 'B', 14)
                self.cell(0, 10, 'High Priority Recommendations', 0, 1, 'L')
                
                self.set_font('Arial', '', 12)
                for i, rec in enumerate(high_priority, 1):
                    rec_text = f"""
                    {i}. {rec.get('title', 'N/A')}
                    Description: {rec.get('description', 'N/A')}
                    Action: {rec.get('action', 'N/A')}
                    Expected Impact: {rec.get('expected_impact', 'N/A')}
                    Time to Results: {rec.get('time_to_results', 'N/A')}
                    """
                    self.multi_cell(0, 8, rec_text)
                    self.ln(5)
    
    def add_appendix(self, df: pd.DataFrame):
        """Add appendix"""
        self.add_page()
        
        self.set_font('Arial', 'B', 16)
        self.cell(0, 15, 'Appendix', 0, 1, 'C')
        
        self.ln(10)
        
        self.set_font('Arial', 'B', 14)
        self.cell(0, 10, 'Data Summary', 0, 1, 'L')
        
        self.set_font('Arial', '', 12)
        summary_text = f"""
        Total Records: {len(df):,}
        Columns: {len(df.columns)}
        Date Range: {df['date'].min()} to {df['date'].max()} if 'date' in df.columns else 'N/A'
        
        Columns Included:
        {', '.join(df.columns.tolist()[:10])}
        {'...' if len(df.columns) > 10 else ''}
        """
        self.multi_cell(0, 8, summary_text)
    
    def _get_grade_from_score(self, score: float) -> str:
        """Get grade from score"""
        if score >= 90:
            return 'A'
        elif score >= 80:
            return 'B'
        elif score >= 70:
            return 'C'
        elif score >= 60:
            return 'D'
        else:
            return 'F'

# Convenience functions
def generate_pdf_report(df: pd.DataFrame, kpis: Dict, recommendations: Dict, analysis_results: Dict) -> bytes:
    """Generate PDF report"""
    generator = InstagramReportGenerator()
    return generator.generate_pdf_report(df, kpis, recommendations, analysis_results)

def generate_excel_report(df: pd.DataFrame, kpis: Dict, recommendations: Dict, analysis_results: Dict) -> bytes:
    """Generate Excel report"""
    generator = InstagramReportGenerator()
    return generator.generate_excel_report(df, kpis, recommendations, analysis_results)

def generate_json_report(df: pd.DataFrame, kpis: Dict, recommendations: Dict, analysis_results: Dict) -> str:
    """Generate JSON report"""
    generator = InstagramReportGenerator()
    return generator.generate_json_report(df, kpis, recommendations, analysis_results)

def generate_all_reports(df: pd.DataFrame, kpis: Dict, recommendations: Dict, analysis_results: Dict) -> Dict[str, bytes]:
    """Generate all report formats"""
    generator = InstagramReportGenerator()
    
    return {
        'pdf': generator.generate_pdf_report(df, kpis, recommendations, analysis_results),
        'excel': generator.generate_excel_report(df, kpis, recommendations, analysis_results),
        'json': generator.generate_json_report(df, kpis, recommendations, analysis_results).encode('utf-8'),
        'csv': generator.generate_csv_exports(df, kpis, recommendations)
    }