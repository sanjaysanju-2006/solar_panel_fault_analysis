using Microsoft.Web.WebView2.WinForms;
using System.Drawing;
using System.Windows.Forms;
internal static class Program {
 [STAThread] static void Main() {
 ApplicationConfiguration.Initialize();
 var form=new Form { Text="Solar Panel Fault Analysis Using Machine Learning", Width=1280, Height=850, MinimumSize=new Size(640,480), BackColor=Color.FromArgb(11,18,32) };
 var web=new WebView2 { Dock=DockStyle.Fill };
 form.Controls.Add(web);
 form.Shown+=async (_,_)=>{try { await web.EnsureCoreWebView2Async(); web.CoreWebView2.Navigate("https://solar-panel-fault-analysis.streamlit.app/"); } catch(Exception e){MessageBox.Show("Microsoft Edge WebView2 Runtime is required. "+e.Message);}};
 Application.Run(form);
 }
}