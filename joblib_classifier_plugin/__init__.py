def classFactory(iface):
    from .plugin import RFClassifierPlugin
    return RFClassifierPlugin(iface)
