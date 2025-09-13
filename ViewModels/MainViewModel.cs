using System.Collections.ObjectModel;
using MaterialDesignThemes.Wpf;

namespace Tranversal.ViewModels
{
    public class SidebarItem
    {
        public string Title { get; set; } = string.Empty; 
        public PackIconKind Icon { get; set; }
        public ObservableCollection<SidebarItem> Items { get; set; } = new ObservableCollection<SidebarItem>();
    }

    public class MainViewModel
    {
        public ObservableCollection<SidebarItem> SidebarItems { get; } = new ObservableCollection<SidebarItem>
        {
            new SidebarItem { Title = "Live Feed", Icon = PackIconKind.Video },
            new SidebarItem { Title = "Alertes", Icon = PackIconKind.Alert },
            new SidebarItem { Title = "Images", Icon = PackIconKind.Image },
            new SidebarItem { Title = "Statistiques", Icon = PackIconKind.ChartLine }
        };
    }
}
