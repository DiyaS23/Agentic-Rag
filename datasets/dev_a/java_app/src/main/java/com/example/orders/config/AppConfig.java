package com.example.orders.config;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Configuration;

@Configuration
public class AppConfig {

    @Value("${app.db.url}")
    private String dbUrl;

    @Value("${app.order.max-items:20}")
    private int maxItems;

    public String getDbUrl() {
        return dbUrl;
    }

    public int getMaxItems() {
        return maxItems;
    }
}
