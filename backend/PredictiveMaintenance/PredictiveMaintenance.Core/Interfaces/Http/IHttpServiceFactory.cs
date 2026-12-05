using System;
using System.Collections.Generic;
using System.Text;

namespace PredictiveMaintenance.Core.Interfaces.Http;

public interface IHttpServiceFactory
{
    IHttpService Create(string serviceName);
}
